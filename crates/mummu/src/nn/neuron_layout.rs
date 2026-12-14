//! A **neuron-contiguous** ("column-unit", SpQt 2511.04477 §4.1 zigzag)
//! weight layout and its gather kernels, so a skipped neuron (or input
//! channel) skips its bytes.
//!
//! A [`ColMat`] holds `y[out] = Σ_i x_i · W[i, :]` with each input `i`'s
//! `out` values stored contiguously, quantized in [`UNIT`]-value units along
//! `out` (f16 scale, f16 min, 4-bit codes: ggml `Q4_1` semantics). For the FFN:
//! - `down` (`in` = neurons): skipping neuron `j` skips its units;
//! - `gate`/`up` transposed (`in` = hidden channels): a zeroed input channel
//!   (WINA / `|x|`) skips its units.
//!
//! Rows of `out` are cut into bands of [`BAND`]: inside a band every input's
//! units sit together, inputs in order, so one task streams one band and a
//! kept input is one contiguous run.
//!
//! The units are a re-quantization of the file's dequantized values (the
//! format is not the file's), so the layout is lossy: it is an auto choice,
//! judged and raced like any other.
//!
//! Kernels: scalar reference everywhere, AVX2 on x86. The aarch64 hook is
//! [`unit_kernel`]: a NEON kernel plugs in there with the same contract.

use rayon::prelude::*;

/// Values per quant unit (along `out`).
pub const UNIT: usize = 32;
/// Bytes per unit: f16 scale, f16 min, `UNIT / 2` code bytes.
pub const UNIT_BYTES: usize = 4 + UNIT / 2;
/// Output rows per band.
pub const BAND: usize = 512;

/// A weight `[in, out]` in the neuron-contiguous layout.
#[derive(Debug, Clone)]
pub struct ColMat {
    pub inp: usize,
    pub out: usize,
    bytes: Vec<u8>,
}

fn f16(b: &[u8]) -> f32 {
    half::f16::from_le_bytes([b[0], b[1]]).to_f32()
}

impl ColMat {
    /// From float `[in, out]` row-major (each input's `out` values in a row).
    /// `out` must be whole units.
    #[must_use]
    pub fn from_in_out(w: &[f32], inp: usize, out: usize) -> Option<Self> {
        if !out.is_multiple_of(UNIT) || w.len() != inp * out {
            return None;
        }
        let mut bytes = vec![0u8; inp * out / UNIT * UNIT_BYTES];
        let bands: Vec<(usize, usize)> = (0..out.div_ceil(BAND)).map(|b| (b * BAND, BAND.min(out - b * BAND))).collect();
        // Each band's block is `inp * len / UNIT` units.
        let mut chunks: Vec<&mut [u8]> = Vec::with_capacity(bands.len());
        let mut rest = bytes.as_mut_slice();
        for &(_, len) in &bands {
            let (a, b) = rest.split_at_mut(inp * len / UNIT * UNIT_BYTES);
            chunks.push(a);
            rest = b;
        }
        chunks.into_par_iter().zip(bands.par_iter()).for_each(|(dst, &(o0, len))| {
            let per = len / UNIT * UNIT_BYTES;
            for i in 0..inp {
                let row = &w[i * out + o0..i * out + o0 + len];
                for (u, vals) in row.chunks_exact(UNIT).enumerate() {
                    quantize_unit(vals, &mut dst[i * per + u * UNIT_BYTES..i * per + (u + 1) * UNIT_BYTES]);
                }
            }
        });
        Some(Self { inp, out, bytes })
    }

    /// Stored bytes.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.bytes.len()
    }

    /// The stored values, dequantized, `[in, out]`.
    #[must_use]
    pub fn dequantize_in_out(&self) -> Vec<f32> {
        let mut w = vec![0f32; self.inp * self.out];
        for b in 0..self.out.div_ceil(BAND) {
            let (o0, len) = (b * BAND, BAND.min(self.out - b * BAND));
            let base = self.inp * o0 / UNIT * UNIT_BYTES;
            let per = len / UNIT * UNIT_BYTES;
            for i in 0..self.inp {
                for u in 0..len / UNIT {
                    let at = base + i * per + u * UNIT_BYTES;
                    let blk = &self.bytes[at..at + UNIT_BYTES];
                    let (d, m) = (f16(&blk[0..2]), f16(&blk[2..4]));
                    for k in 0..UNIT {
                        let q = if k < UNIT / 2 { blk[4 + k] & 15 } else { blk[4 + k - UNIT / 2] >> 4 };
                        w[i * self.out + o0 + u * UNIT + k] = d * f32::from(q) + m;
                    }
                }
            }
        }
        w
    }

    /// `y[out] = Σ_{i ∈ kept} x[i] · W[i, :]` for one row `x[in]`; `kept`
    /// ascending input indices (`None`: every input with `x[i] != 0`).
    #[must_use]
    pub fn gemv(&self, x: &[f32], kept: Option<&[u32]>) -> Vec<f32> {
        assert_eq!(x.len(), self.inp, "activation shape");
        let owned: Vec<u32>;
        let kept = if let Some(k) = kept {
            k
        } else {
            owned = (0..self.inp as u32).filter(|&i| x[i as usize] != 0.0).collect();
            &owned
        };
        let nb = self.out.div_ceil(BAND);
        // Split the kept inputs so there are about 2 tasks per thread.
        let threads = rayon::current_num_threads().max(1);
        let slices = (2 * threads).div_ceil(nb).max(1).min(kept.len().max(1));
        let per = kept.len().div_ceil(slices).max(1);
        let kern = unit_kernel();
        let partials: Vec<(usize, Vec<f32>)> = (0..nb * slices)
            .into_par_iter()
            .map(|t| {
                let (b, s) = (t / slices, t % slices);
                let (o0, len) = (b * BAND, BAND.min(self.out - b * BAND));
                let base = self.inp * o0 / UNIT * UNIT_BYTES;
                let stride = len / UNIT * UNIT_BYTES;
                let ks = &kept[(s * per).min(kept.len())..((s + 1) * per).min(kept.len())];
                let mut acc = vec![0f32; len];
                kern(&self.bytes[base..base + self.inp * stride], stride, x, ks, &mut acc);
                (b, acc)
            })
            .collect();
        let mut y = vec![0f32; self.out];
        for (b, acc) in partials {
            for (d, v) in y[b * BAND..].iter_mut().zip(&acc) {
                *d += v;
            }
        }
        y
    }
}

fn quantize_unit(v: &[f32], dst: &mut [u8]) {
    let (lo, hi) = v.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), &x| (a.min(x), b.max(x)));
    let d = (hi - lo) / 15.0;
    let dh = half::f16::from_f32(d);
    let mh = half::f16::from_f32(lo);
    let (d, lo) = (dh.to_f32(), mh.to_f32());
    let id = if d > 0.0 { 1.0 / d } else { 0.0 };
    dst[0..2].copy_from_slice(&dh.to_le_bytes());
    dst[2..4].copy_from_slice(&mh.to_le_bytes());
    let q = |x: f32| ((x - lo) * id).round().clamp(0.0, 15.0) as u8;
    for k in 0..UNIT / 2 {
        dst[4 + k] = q(v[k]) | (q(v[k + UNIT / 2]) << 4);
    }
}

/// `acc[len] += Σ_{i ∈ kept} x[i] · unit-row i` over one band: `band` holds
/// every input's `stride` bytes in input order.
pub type UnitKernel = fn(band: &[u8], stride: usize, x: &[f32], kept: &[u32], acc: &mut [f32]);

/// The widest kernel this CPU runs. aarch64: the NEON kernel goes here.
#[must_use]
pub fn unit_kernel() -> UnitKernel {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            // SAFETY: the features were detected above.
            return |b, s, x, k, a| unsafe { band_avx2(b, s, x, k, a) };
        }
    }
    band_scalar
}

/// The reference kernel.
pub fn band_scalar(band: &[u8], stride: usize, x: &[f32], kept: &[u32], acc: &mut [f32]) {
    for &i in kept {
        let xi = x[i as usize];
        let row = &band[i as usize * stride..(i as usize + 1) * stride];
        for (u, blk) in row.chunks_exact(UNIT_BYTES).enumerate() {
            let (s, c) = (xi * f16(&blk[0..2]), xi * f16(&blk[2..4]));
            for k in 0..UNIT / 2 {
                acc[u * UNIT + k] += s * f32::from(blk[4 + k] & 15) + c;
                acc[u * UNIT + k + UNIT / 2] += s * f32::from(blk[4 + k] >> 4) + c;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn band_avx2(band: &[u8], stride: usize, x: &[f32], kept: &[u32], acc: &mut [f32]) {
    use std::arch::x86_64::*;
    let units = stride / UNIT_BYTES;
    debug_assert_eq!(acc.len(), units * UNIT);
    // Four inputs per pass over the accumulator (one load/store of acc per
    // four units).
    let mut k = 0;
    // SAFETY: every index below is bounded by `band`/`acc` (checked by the
    // debug asserts and the slice math); unaligned loads/stores only.
    unsafe {
        let mask = _mm_set1_epi8(15);
        let unit = |p: *const u8, xi: f32| -> (__m256, __m256, __m256, __m256) {
            let d = _mm_cvtsi32_si128(i32::from(std::ptr::read_unaligned(p.cast::<u16>())));
            let m = _mm_cvtsi32_si128(i32::from(std::ptr::read_unaligned(p.add(2).cast::<u16>())));
            let s = _mm256_set1_ps(xi * _mm_cvtss_f32(_mm_cvtph_ps(d)));
            let c = _mm256_set1_ps(xi * _mm_cvtss_f32(_mm_cvtph_ps(m)));
            let q = _mm_loadu_si128(p.add(4).cast());
            let lo = _mm_and_si128(q, mask);
            let hi = _mm_and_si128(_mm_srli_epi16(q, 4), mask);
            let f = |v: __m128i| _mm256_fmadd_ps(s, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(v)), c);
            (f(lo), f(_mm_srli_si128(lo, 8)), f(hi), f(_mm_srli_si128(hi, 8)))
        };
        while k + 4 <= kept.len() {
            let ids = [kept[k] as usize, kept[k + 1] as usize, kept[k + 2] as usize, kept[k + 3] as usize];
            let xs = [x[ids[0]], x[ids[1]], x[ids[2]], x[ids[3]]];
            let ps = ids.map(|i| band.as_ptr().add(i * stride));
            for u in 0..units {
                let a = acc.as_mut_ptr().add(u * UNIT);
                let mut v = [_mm256_loadu_ps(a), _mm256_loadu_ps(a.add(8)), _mm256_loadu_ps(a.add(16)), _mm256_loadu_ps(a.add(24))];
                for n in 0..4 {
                    let (a0, a1, a2, a3) = unit(ps[n].add(u * UNIT_BYTES), xs[n]);
                    v[0] = _mm256_add_ps(v[0], a0);
                    v[1] = _mm256_add_ps(v[1], a1);
                    v[2] = _mm256_add_ps(v[2], a2);
                    v[3] = _mm256_add_ps(v[3], a3);
                }
                _mm256_storeu_ps(a, v[0]);
                _mm256_storeu_ps(a.add(8), v[1]);
                _mm256_storeu_ps(a.add(16), v[2]);
                _mm256_storeu_ps(a.add(24), v[3]);
            }
            k += 4;
        }
        for &i in &kept[k..] {
            let p = band.as_ptr().add(i as usize * stride);
            let xi = x[i as usize];
            for u in 0..units {
                let a = acc.as_mut_ptr().add(u * UNIT);
                let (a0, a1, a2, a3) = unit(p.add(u * UNIT_BYTES), xi);
                _mm256_storeu_ps(a, _mm256_add_ps(_mm256_loadu_ps(a), a0));
                _mm256_storeu_ps(a.add(8), _mm256_add_ps(_mm256_loadu_ps(a.add(8)), a1));
                _mm256_storeu_ps(a.add(16), _mm256_add_ps(_mm256_loadu_ps(a.add(16)), a2));
                _mm256_storeu_ps(a.add(24), _mm256_add_ps(_mm256_loadu_ps(a.add(24)), a3));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The fast neuron-sparse FFN: per pool, per layer, self-calibrating.
// ---------------------------------------------------------------------------

use std::collections::HashMap;
use std::sync::{Arc, Mutex, RwLock};

use burn::tensor::{Tensor, TensorData};

use super::ExpertPool;
use super::kquant::{self, KQuantWeight};

/// A fast option ([`OPTIONS`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Fast {
    /// TEAL input side: skip input channels with `|x_i|` under the layer's
    /// threshold (calibrated to `sparsity`); `gate`/`up` in the column-unit
    /// layout, `down` native.
    Input { sparsity: f32 },
    /// M-COUNTDOWN + CMoE shared set: `up` native in full, then only the
    /// neurons with `|u_j|` over the layer's threshold (calibrated to
    /// `sparsity`) or in the layer's always-on `hot` share run `gate`
    /// (native rows, exact) and `down` (column-unit layout).
    UpHot { sparsity: f32, hot: f32 },
}

/// The settings the auto knob offers, after "off" (mildest first).
pub const OPTIONS: [Fast; 3] = [
    Fast::Input { sparsity: 0.4 },
    Fast::UpHot { sparsity: 0.4, hot: 0.1 },
    Fast::UpHot { sparsity: 0.5, hot: 0.1 },
];

/// Rows sampled per layer before its threshold freezes (dense meanwhile).
const CALIB_ROWS: usize = 64;

#[derive(Default)]
struct Layer {
    /// Calibration: sampled signal magnitudes, per-neuron Σ|a|, rows seen.
    samples: Vec<f32>,
    mean_act: Vec<f64>,
    rows: usize,
    /// Frozen: threshold and always-on neurons (ascending).
    thresh: Option<f32>,
    hot: Vec<u32>,
    gate_t: Option<Arc<ColMat>>,
    up_t: Option<Arc<ColMat>>,
    down_c: Option<Arc<ColMat>>,
}

struct PoolState {
    fast: Fast,
    /// The cache key thresholds persist under (`None`: not persisted).
    key: Option<String>,
    layers: Vec<Mutex<Layer>>,
}

static STATES: RwLock<Option<HashMap<usize, Arc<PoolState>>>> = RwLock::new(None);

fn pool_key(pool: &ExpertPool) -> usize {
    std::ptr::from_ref(pool) as usize
}

#[derive(serde::Serialize, serde::Deserialize)]
struct Saved {
    thresh: Vec<Option<f32>>,
    hot: Vec<Vec<u32>>,
}

/// Install `fast` on `pool` (`None`: off), thresholds cached under `id`
/// (calibrated on the pool's first rows when not cached yet).
pub fn set(pool: &ExpertPool, fast: Option<Fast>, id: Option<&str>) {
    let mut g = STATES.write().expect("neuron layout lock");
    let map = g.get_or_insert_with(HashMap::new);
    let Some(fast) = fast else {
        map.remove(&pool_key(pool));
        return;
    };
    let n = pool.num_layers();
    let key = id.map(|id| format!("neuron-layout-v1-{id}-{fast:?}"));
    let saved: Option<Saved> = key.as_deref().and_then(crate::persist::read).and_then(|s| serde_json::from_str(&s).ok());
    let layers = (0..n)
        .map(|l| {
            let mut ly = Layer::default();
            if let Some(sv) = saved.as_ref().filter(|s| s.thresh.len() == n) {
                ly.thresh = sv.thresh[l];
                ly.hot.clone_from(&sv.hot[l]);
            }
            Mutex::new(ly)
        })
        .collect();
    map.insert(pool_key(pool), Arc::new(PoolState { fast, key, layers }));
}

/// Is a fast option installed on `pool`?
#[must_use]
pub fn active(pool: &ExpertPool) -> Option<Fast> {
    STATES.read().ok()?.as_ref()?.get(&pool_key(pool)).map(|s| s.fast)
}

fn host(t: Tensor<2>) -> Vec<f32> {
    t.into_data().convert::<f32>().try_to_vec::<f32>().expect("neuron layout read back")
}

fn silu(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

fn quantile(mut v: Vec<f32>, q: f32) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    let i = ((v.len() as f32 * q) as usize).min(v.len() - 1);
    *v.select_nth_unstable_by(i, f32::total_cmp).1
}

/// The native sites of a layer's `(gate, up, down)`, when all three run
/// their native kernels.
fn sites(w: &super::ExpertWeights) -> Option<[Arc<kquant::Site>; 3]> {
    let s = [kquant::site(&w.gate.id)?, kquant::site(&w.up.id)?, kquant::site(&w.down.id)?];
    s.iter().all(|s| s.is_native()).then_some(s)
}

fn col(w: &KQuantWeight) -> Arc<ColMat> {
    // Burn `[in, out]`: each input's `out` values contiguous.
    Arc::new(ColMat::from_in_out(&w.dequantize_in_out(), w.inp, w.out).expect("whole units"))
}

/// The pool's hook: `Some(output)` when the fast path handles this call.
/// Multi-row calls (and a layer still calibrating) run dense; calibration
/// samples them.
pub fn run(pool: &ExpertPool, layer: usize, xt: &Tensor<2>) -> Option<Tensor<2>> {
    let st = STATES.read().ok()?.as_ref()?.get(&pool_key(pool)).cloned()?;
    if pool.whole_folds(layer).is_some() {
        return None;
    }
    let w = pool.whole_weights(layer)?;
    let [g_site, u_site, d_site] = sites(&w)?;
    let (gw, uw, dw) = (g_site.weight(), u_site.weight(), d_site.weight());
    let (h, inter) = (gw.inp, gw.out);
    if !h.is_multiple_of(UNIT) || !inter.is_multiple_of(UNIT) {
        return None;
    }
    let [rows, _] = xt.dims();
    let mut ly = st.layers[layer].lock().expect("neuron layout layer");
    if ly.thresh.is_none() {
        // Calibrate on these rows (they run dense).
        let x = host(xt.clone());
        let take = rows.min(CALIB_ROWS - ly.rows.min(CALIB_ROWS));
        let x = &x[..take * h];
        match st.fast {
            Fast::Input { .. } => ly.samples.extend(x.iter().map(|v| v.abs())),
            Fast::UpHot { .. } => {
                let u = uw.matmul(x, take);
                let g = gw.matmul(x, take);
                ly.samples.extend(u.iter().map(|v| v.abs()));
                if ly.mean_act.is_empty() {
                    ly.mean_act = vec![0f64; inter];
                }
                for (k, (gv, uv)) in g.iter().zip(&u).enumerate() {
                    ly.mean_act[k % inter] += f64::from((silu(*gv) * uv).abs());
                }
            }
        }
        ly.rows += take;
        if ly.rows >= CALIB_ROWS {
            let samples = std::mem::take(&mut ly.samples);
            match st.fast {
                Fast::Input { sparsity } => ly.thresh = Some(quantile(samples, sparsity)),
                Fast::UpHot { sparsity, hot } => {
                    ly.thresh = Some(quantile(samples, sparsity));
                    let m = std::mem::take(&mut ly.mean_act);
                    let mut idx: Vec<u32> = (0..inter as u32).collect();
                    idx.sort_unstable_by(|&a, &b| m[b as usize].total_cmp(&m[a as usize]));
                    idx.truncate((hot * inter as f32).round() as usize);
                    idx.sort_unstable();
                    ly.hot = idx;
                }
            }
            drop(ly);
            persist(&st);
        }
        return None;
    }
    if rows != 1 {
        return None;
    }
    let t = ly.thresh.expect("calibrated");
    let device = xt.device();
    let x = host(xt.clone());
    let y = match st.fast {
        Fast::Input { .. } => {
            let gt = Arc::clone(ly.gate_t.get_or_insert_with(|| col(gw)));
            let ut = Arc::clone(ly.up_t.get_or_insert_with(|| col(uw)));
            drop(ly);
            let kept: Vec<u32> = (0..h as u32).filter(|&i| x[i as usize].abs() >= t).collect();
            let (g, u) = rayon::join(|| gt.gemv(&x, Some(&kept)), || ut.gemv(&x, Some(&kept)));
            let a: Vec<f32> = g.iter().zip(&u).map(|(g, u)| silu(*g) * u).collect();
            dw.matmul(&a, 1)
        }
        Fast::UpHot { .. } => {
            let dc = Arc::clone(ly.down_c.get_or_insert_with(|| col(dw)));
            let hot = ly.hot.clone();
            drop(ly);
            let u = uw.matmul(&x, 1);
            // Kept: over threshold, or always-on (merge of two ascending lists).
            let mut kept = Vec::with_capacity(inter / 2);
            let mut hi = hot.iter().peekable();
            for (j, v) in u.iter().enumerate() {
                let j = j as u32;
                let is_hot = hi.peek().is_some_and(|&&k| k == j);
                if is_hot {
                    hi.next();
                }
                if is_hot || v.abs() >= t {
                    kept.push(j);
                }
            }
            let g = gw.matmul_rows(&x, &kept);
            let mut a = vec![0f32; inter];
            for (&j, gv) in kept.iter().zip(&g) {
                a[j as usize] = silu(*gv) * u[j as usize];
            }
            dc.gemv(&a, Some(&kept))
        }
    };
    Some(Tensor::from_data(TensorData::new(y, [1, h]), (&device, crate::backend::float_dtype(&device))))
}

/// Can `pool` run a fast option: some layer's whole `SwiGLU` weights are
/// native k-quant sites with whole-unit widths, unfolded?
#[must_use]
pub fn eligible(pool: &ExpertPool) -> bool {
    (0..pool.num_layers()).any(|l| {
        pool.whole_folds(l).is_none()
            && pool.whole_weights(l).is_some_and(|w| {
                [&w.gate, &w.up, &w.down].iter().all(|p| kquant::site(&p.id).is_some_and(|s| s.weight().inp.is_multiple_of(UNIT) && s.weight().out.is_multiple_of(UNIT)))
            })
    })
}

/// The auto knob `ffn-neuron-skip` over `pool`: setting 0 off (dense, the
/// file's blocks), then each of [`OPTIONS`] (lossy: judged and raced, so
/// one is kept only where it is measurably faster and quality holds).
/// Thresholds are calibrated on the pool's first rows and cached under `id`.
#[must_use]
pub fn knob(pool: &Arc<ExpertPool>, id: &str) -> Option<(crate::auto::Knob, Box<dyn Fn(usize)>)> {
    if !eligible(pool) {
        return None;
    }
    let (pool, id) = (Arc::clone(pool), id.to_string());
    Some((
        crate::auto::Knob { name: "ffn-neuron-skip".into(), settings: OPTIONS.len() + 1 },
        Box::new(move |s| set(&pool, s.checked_sub(1).and_then(|i| OPTIONS.get(i).copied()), Some(&id))),
    ))
}

fn persist(st: &PoolState) {
    let Some(key) = &st.key else { return };
    let mut thresh = Vec::with_capacity(st.layers.len());
    let mut hot = Vec::with_capacity(st.layers.len());
    for l in &st.layers {
        let l = l.lock().expect("neuron layout layer");
        thresh.push(l.thresh);
        hot.push(l.hot.clone());
    }
    if thresh.iter().all(Option::is_some)
        && let Ok(s) = serde_json::to_string(&Saved { thresh, hot })
    {
        crate::persist::write(key, &s);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(s: &mut u64) -> f32 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
    }

    #[test]
    fn kernels_match_the_dequantized_weight() {
        let (inp, out) = (37, 3 * BAND + 64);
        let mut s = 5u64;
        let w: Vec<f32> = (0..inp * out).map(|_| lcg(&mut s)).collect();
        let m = ColMat::from_in_out(&w, inp, out).expect("whole units");
        let wq = m.dequantize_in_out();
        // Re-quantization error is within half a step of each unit's range.
        for (a, b) in w.iter().zip(&wq) {
            assert!((a - b).abs() <= 0.5 / 15.0 + 1e-3, "{a} vs {b}");
        }
        let x: Vec<f32> = (0..inp).map(|i| if i % 3 == 0 { 0.0 } else { lcg(&mut s) }).collect();
        let kept: Vec<u32> = (0..inp as u32).filter(|&i| x[i as usize] != 0.0).collect();
        let y = m.gemv(&x, None);
        let y2 = m.gemv(&x, Some(&kept));
        for o in 0..out {
            let want: f32 = (0..inp).map(|i| x[i] * wq[i * out + o]).sum();
            assert!((y[o] - want).abs() < 1e-4, "o{o}: {} vs {want}", y[o]);
            assert!((y2[o] - want).abs() < 1e-4);
        }
        // The scalar reference agrees with the picked kernel.
        let stride = BAND / UNIT * UNIT_BYTES;
        let (mut a1, mut a2) = (vec![0f32; BAND], vec![0f32; BAND]);
        band_scalar(&m.bytes[..inp * stride], stride, &x, &kept, &mut a1);
        unit_kernel()(&m.bytes[..inp * stride], stride, &x, &kept, &mut a2);
        for (p, q) in a1.iter().zip(&a2) {
            assert!((p - q).abs() < 1e-4);
        }
    }

    #[test]
    fn native_row_subset_is_bit_identical() {
        use super::kquant::{KQuantWeight, Kind};
        let (out, inp) = (70, 512);
        let mut s = 11u64;
        let mut b = Vec::new();
        for _ in 0..out * inp / 256 {
            let mut blk: Vec<u8> = (0..144).map(|_| (lcg(&mut s) * 255.0 + 128.0) as u8).collect();
            blk[0..2].copy_from_slice(&half::f16::from_f32(0.01).to_le_bytes());
            blk[2..4].copy_from_slice(&half::f16::from_f32(0.003).to_le_bytes());
            b.extend(blk);
        }
        let w = KQuantWeight::new(Kind::Q4K, out, inp, b).expect("blocks");
        let x: Vec<f32> = (0..inp).map(|_| lcg(&mut s)).collect();
        let full = w.matmul(&x, 1);
        let ids: Vec<u32> = (0..out as u32).filter(|i| i % 3 != 1).collect();
        let sub = w.matmul_rows(&x, &ids);
        for (k, &o) in ids.iter().enumerate() {
            assert_eq!(sub[k].to_bits(), full[o as usize].to_bits(), "row {o}");
        }
    }
}
