//! Host (CPU) tiled attention with an online softmax: the flash-attention
//! schedule, in the shape of ggml's CPU `flash_attn_ext_tiled`.
//!
//! The materialised path builds `[b, nh, t, kv]` f32 scores, masks and
//! softmaxes them as whole tensors, then multiplies by `V` (after
//! `repeat_kv` copies every KV head `group` times). At a 4096-token prefill
//! that is ~2x the useful work (the masked upper triangle is computed and
//! thrown away) plus several full passes over a 64 MiB score buffer per
//! slice. Here a tile of query rows walks the key blocks it can see — the
//! causal triangle stops it at its last visible key — keeping scores,
//! running max and running sum in L1, and reads each KV head in place for
//! all the query heads that share it.
//!
//! Exactness: the same f32 dot products and exponentials as the reference,
//! reordered (online softmax rescales partial sums). Whether this is taken is
//! auto's call ([`super::attention`] races it against the materialised path
//! with the same quality check the GPU fused kernel goes through).

use burn::backend::tensor::FloatTensor;
use burn::backend::{Backend, Flex, backend_extension};
use burn::tensor::{DType, Tensor};
use rayon::prelude::*;

use crate::flex::elementwise::exp;

/// Query rows per tile (ggml uses 32-64 on x86).
const QT: usize = 32;
/// Keys per block.
const KB: usize = 64;
/// Query rows per KV head below which the keys are read as stored: the
/// transpose costs about as much as this many rows' dots.
const DIRECT_ROWS: usize = 16;
/// Most partial sums per KV head in [`attend_direct`]: enough for the tasks
/// of many threads, few enough that adding them up is nothing.
const UNITS: usize = 32;
/// Multiplies below which one thread beats waking others.
const SERIAL_MACS: usize = 1 << 17;

/// Attention on the host: `q [b, nh, t, hd]`, `k`/`v [b, nkv, kv, hd]` →
/// `[b, nh, t, hd]` in `q`'s dtype. `causal`: query `i` sees keys
/// `0..=kv - t + i`; otherwise every key.
///
/// # Panics
///
/// If `nh` is not a multiple of `nkv` or `kv < t` under `causal`.
pub fn attention(q: Tensor<4>, k: Tensor<4>, v: Tensor<4>, scale: f32, causal: bool) -> Tensor<4> {
    let dt = q.dtype();
    let [_, nh, t, _] = q.dims();
    let [_, nkv, kv, _] = k.dims();
    assert!(nkv >= 1 && nh.is_multiple_of(nkv), "host attention: {nh} heads over {nkv} kv heads");
    assert!(!causal || kv >= t, "host attention: causal with fewer keys ({kv}) than queries ({t})");
    let f = |x: Tensor<4>| x.cast(DType::F32).into_dispatch();
    Tensor::<4>::from_dispatch(<burn::backend::Dispatch as HostAttnOps>::host_attention(f(q), f(k), f(v), scale, causal)).cast(dt)
}

#[backend_extension(Flex)]
/// The tiled attention over the host tensors' own buffers: the KV cache is
/// read in place (it is shared with the cache entry, so taking its data
/// would copy every cached key and value on every step).
pub trait HostAttnOps: Backend {
    /// [`attention`] in f32.
    fn host_attention(q: FloatTensor<Self>, k: FloatTensor<Self>, v: FloatTensor<Self>, scale: f32, causal: bool) -> FloatTensor<Self>;
    /// [`append`] in f32 or f16.
    fn host_append(past: FloatTensor<Self>, new: FloatTensor<Self>) -> FloatTensor<Self>;
    /// [`reserve`] in f32 or f16.
    fn host_reserve(past: FloatTensor<Self>, rows: usize) -> FloatTensor<Self>;
}

mod flex_impl {
    use burn::backend::Flex;
    use burn::backend::tensor::FloatTensor;
    use burn::tensor::{DType, TensorData};
    use burn_flex::{FlexTensor, Layout};

    /// Fewest rows of room a new cache has.
    const MIN_ROOM: usize = 64;

    /// The `[b, heads, rows, hd]` values of `x` in place and the rows each
    /// head has room for, when its heads lie one after another
    /// ([`super::append`]).
    fn heads(x: &FlexTensor) -> Option<(&[f32], usize)> {
        let [b, n, rows, hd]: [usize; 4] = x.layout().shape().dims();
        let s: Vec<usize> = x.layout().strides().iter().map(|&s| usize::try_from(s).ok()).collect::<Option<_>>()?;
        let cap = if n > 1 { s[1] / hd } else { rows };
        let whole = (hd < 2 || s[3] == 1) && (rows < 2 || s[2] == hd) && (n < 2 || (s[1] == cap * hd && cap >= rows)) && (b < 2 || s[0] == n * cap * hd);
        whole.then(|| (&x.storage::<f32>()[x.layout().start_offset()..], cap))
    }

    impl super::HostAttnOps for Flex {
        fn host_attention(q: FloatTensor<Self>, k: FloatTensor<Self>, v: FloatTensor<Self>, scale: f32, causal: bool) -> FloatTensor<Self> {
            let q = q.to_contiguous();
            let k = if heads(&k).is_some() { k } else { k.to_contiguous() };
            let v = if heads(&v).is_some() { v } else { v.to_contiguous() };
            let dims: [usize; 4] = q.layout().shape().dims();
            let [_, nkv, kv, _]: [usize; 4] = k.layout().shape().dims();
            let (qs, ks, vs) = (q.as_slice::<f32>().expect("contiguous f32"), heads(&k).expect("whole heads"), heads(&v).expect("whole heads"));
            FlexTensor::from_data(TensorData::new(super::attend_host(qs, ks, vs, dims, [nkv, kv], scale, causal), dims))
        }

        fn host_append(past: FloatTensor<Self>, new: FloatTensor<Self>) -> FloatTensor<Self> {
            match past.dtype() {
                DType::F16 => append_f16(past, &new),
                _ => append_f32(past, &new),
            }
        }

        fn host_reserve(past: FloatTensor<Self>, rows: usize) -> FloatTensor<Self> {
            if past.layout().shape()[2] >= rows {
                return past;
            }
            match past.dtype() {
                DType::F16 => grow_f16(past, rows, roomy(rows)).0,
                _ => grow_f32(past, rows, roomy(rows)).0,
            }
        }
    }

    /// The rows a cache of `rows` is given room for: a quarter more, so each
    /// row is copied a few times in all, however long the text gets.
    fn roomy(rows: usize) -> usize {
        rows + (rows / 4).max(MIN_ROOM)
    }

    macro_rules! append_rows {
        ($($append:ident, $grow:ident: $e:ty),*) => {$(
            fn $append(past: FlexTensor, new: &FlexTensor) -> FlexTensor {
                let [b, n, rows, hd]: [usize; 4] = past.layout().shape().dims();
                let t = new.layout().shape()[2];
                let all = rows + t;
                let new = new.to_contiguous();
                let (mut to, cap) = $grow(past, all, roomy(all));
                let slots = to.try_storage_mut::<$e>().expect("a cache of its own");
                for (h, src) in new.storage::<$e>().chunks_exact((t * hd).max(1)).enumerate() {
                    slots[(h * cap + rows) * hd..][..t * hd].copy_from_slice(src);
                }
                to.with_layout(spaced([b, n, all, hd], cap))
            }

            /// `past` where it is a cache made here, nobody else's, with room
            /// for `need` rows; else its rows in a new one with room for
            /// `cap`. With the room there is.
            fn $grow(mut past: FlexTensor, need: usize, cap: usize) -> (FlexTensor, usize) {
                let dims @ [b, n, rows, hd]: [usize; 4] = past.layout().shape().dims();
                let (heads, dtype) = (b * n, past.dtype());
                let have = past.storage::<$e>().len() / (heads * hd).max(1);
                let made_here = past.layout().start_offset() == 0 && past.layout().strides() == spaced(dims, have).strides() && past.storage::<$e>().len() == heads * have * hd;
                if made_here && need <= have && past.try_storage_mut::<$e>().is_some() {
                    return (past, have);
                }
                let mut buf = FlexTensor::zeros([b, n, cap, hd].into(), dtype);
                let old = past.to_contiguous();
                let to = buf.try_storage_mut::<$e>().expect("a fresh buffer");
                for (h, src) in old.storage::<$e>().chunks_exact((rows * hd).max(1)).enumerate() {
                    to[h * cap * hd..][..rows * hd].copy_from_slice(src);
                }
                (buf.with_layout(spaced(dims, cap)), cap)
            }
        )*};
    }
    append_rows!(append_f32, grow_f32: f32, append_f16, grow_f16: burn::tensor::f16);

    /// `[b, heads, rows, hd]` with each head's rows at the front of room for
    /// `cap`.
    fn spaced([b, n, rows, hd]: [usize; 4], cap: usize) -> Layout {
        Layout::new([b, n, rows, hd].into(), [n * cap * hd, cap * hd, hd, 1].map(usize::cast_signed).to_vec(), 0)
    }
}

/// `new [b, heads, t, hd]` after `past [b, heads, rows, hd]`, on the host.
///
/// In place, into room kept behind each head's rows, where `past` is the
/// only holder of a cache this made; else into a new one with room. A step
/// that copies its whole cache costs the more the longer the text is: at a
/// few thousand tokens as much as the model's products.
pub fn append(past: Tensor<4>, new: Tensor<4>) -> Tensor<4> {
    Tensor::from_dispatch(<burn::backend::Dispatch as HostAttnOps>::host_append(past.into_dispatch(), new.into_dispatch()))
}

/// `past` with room for `rows` rows in all. For a prompt read in pieces: a
/// cache that grows piece by piece leaves its outgrown copies behind, about
/// as many bytes as it ends with (OLMoE, 4096 tokens: 1 GB).
pub fn reserve(past: Tensor<4>, rows: usize) -> Tensor<4> {
    Tensor::from_dispatch(<burn::backend::Dispatch as HostAttnOps>::host_reserve(past.into_dispatch(), rows))
}

/// Host body of [`attention`] over row-major slices; `k` and `v` come with
/// the rows each of their heads has room for (`kv` of them filled).
#[must_use]
pub fn attend_host(
    q: &[f32],
    (k, k_cap): (&[f32], usize),
    (v, v_cap): (&[f32], usize),
    [b, nh, t, hd]: [usize; 4],
    [nkv, kv]: [usize; 2],
    scale: f32,
    causal: bool,
) -> Vec<f32> {
    let group = nh / nkv;
    let past = kv - t.min(kv);
    // Key rows of the transpose below, padded to whole key blocks so the
    // score loop has a fixed trip count (its accumulators stay in registers).
    let kvp = kv.next_multiple_of(KB);
    if t * group < DIRECT_ROWS {
        return attend_direct(q, (k, k_cap), (v, v_cap), [b, nh, t, hd], [nkv, kv], scale, causal);
    }
    // K transposed per KV head, `[b, nkv, hd, kv]`: the score loop then
    // runs along contiguous keys (vectorises over a key block).
    let mut kt = vec![0f32; b * nkv * hd * kvp];
    kt.par_chunks_mut(hd * kvp).enumerate().for_each(|(bh, dst)| {
        let src = &k[bh * k_cap * hd..][..kv * hd];
        for j in 0..kv {
            for d in 0..hd {
                dst[d * kvp + j] = src[j * hd + d];
            }
        }
    });
    let mut out = vec![0f32; b * nh * t * hd];
    let tiles = t.div_ceil(QT);
    // One task per (batch, head, query tile); the causal triangle makes
    // them uneven, which rayon's stealing absorbs.
    out.par_chunks_mut(t * hd).enumerate().for_each(|(bh, oh)| {
        let (bi, h) = (bh / nh, bh % nh);
        let kh = bi * nkv + h / group;
        let qh = &q[bh * t * hd..][..t * hd];
        let kth = &kt[kh * hd * kvp..][..hd * kvp];
        let vh = &v[kh * v_cap * hd..][..kv * hd];
        oh.par_chunks_mut(QT * hd).enumerate().for_each(|(ti, ot)| {
            let r0 = ti * QT;
            let rows = ot.len() / hd;
            debug_assert!(ti < tiles);
            tile(&qh[r0 * hd..][..rows * hd], kth, vh, ot, Tile { r0, rows, hd, kv, kvp, past, scale, causal });
        });
    });
    out
}

/// [`attend_host`] for a few query rows (decode, a verify window), which
/// cannot pay for transposing the whole cache: they dot the keys as stored.
///
/// All rows that share a KV head go through its keys and values together, a
/// span of keys to a task: a long cache streams from memory once, however
/// many query heads read it, and few KV heads still keep every thread busy.
/// Every [`UNITS`]-th of the keys leaves its own maximum, sum and weighted
/// values, and one softmax is put together from them. That division depends
/// on the length alone, so how many of them a task takes changes no bit.
fn attend_direct(
    q: &[f32],
    (k, k_cap): (&[f32], usize),
    (v, v_cap): (&[f32], usize),
    [b, nh, t, hd]: [usize; 4],
    [nkv, kv]: [usize; 2],
    scale: f32,
    causal: bool,
) -> Vec<f32> {
    // The query heads of a KV head are neighbours, so its rows are too.
    let rows = nh / nkv * t;
    let heads = b * nkv;
    let threads = rayon::current_num_threads();
    let unit = KB * kv.div_ceil(KB).div_ceil(UNITS);
    let units = kv.div_ceil(unit);
    let run = |pieces: usize| {
        let each = units.div_ceil(pieces.div_ceil(heads));
        let spans = units.div_ceil(each);
        // Per unit and row: the maximum, the sum, then the values.
        let part = rows * (2 + hd);
        let mut parts = vec![0f32; heads * units * part];
        let to = parts.as_mut_ptr() as usize;
        let one = |i: usize| {
            let (h, first) = (i / spans, i % spans * each);
            for u in first..units.min(first + each) {
                let j0 = u * unit;
                let n = unit.min(kv - j0);
                // SAFETY: each task owns its units; `parts` outlives the loop.
                let to = unsafe { std::slice::from_raw_parts_mut((to as *mut f32).add((h * units + u) * part), part) };
                let p = Span { t, hd, j0, past: if causal { kv - t.min(kv) } else { kv }, scale };
                keys(&q[h * rows * hd..][..rows * hd], &k[(h * k_cap + j0) * hd..][..n * hd], &v[(h * v_cap + j0) * hd..][..n * hd], to, p);
            }
        };
        if pieces == 1 {
            (0..heads * spans).for_each(one);
        } else {
            crate::flex::team::each(heads * spans, one);
        }
        let mut out = vec![0f32; b * nh * t * hd];
        for (r, o) in out.chunks_exact_mut(hd).enumerate() {
            let (h, r) = (r / rows, r % rows);
            let mine = || (0..units).map(|u| &parts[(h * units + u) * part..][r * (2 + hd)..][..2 + hd]);
            let top = mine().map(|p| p[0]).fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0f32;
            for p in mine().filter(|p| p[1] > 0.0) {
                let share = exp(p[0] - top);
                sum += p[1] * share;
                for (o, &v) in o.iter_mut().zip(&p[2..]) {
                    *o = share.mul_add(v, *o);
                }
            }
            let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
            o.iter_mut().for_each(|o| *o *= inv);
        }
        out
    };
    if b * nh * t * kv * hd < SERIAL_MACS {
        return run(1);
    }
    // The cache grows by a row a step: lengths within a factor of two race
    // together.
    let shape = crate::flex::grain::Shape { out: b * nh * t * hd, bytes: heads * kv.next_power_of_two() * hd * 8, rows: 1 };
    crate::flex::grain::raced(shape, threads, |each| run(each * threads))
}

/// Keys `j0..` of one KV head for [`keys`].
#[derive(Clone, Copy)]
struct Span {
    /// Consecutive query rows of a head: row `i` sees `past + i + 1` keys.
    t: usize,
    hd: usize,
    j0: usize,
    past: usize,
    scale: f32,
}

fn keys(q: &[f32], k: &[f32], v: &[f32], o: &mut [f32], p: Span) {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx2,fma")]
        unsafe fn avx512(q: &[f32], k: &[f32], v: &[f32], o: &mut [f32], p: Span) {
            keys_body(q, k, v, o, p);
        }
        #[target_feature(enable = "avx2,fma")]
        unsafe fn avx2(q: &[f32], k: &[f32], v: &[f32], o: &mut [f32], p: Span) {
            keys_body(q, k, v, o, p);
        }
        if std::arch::is_x86_feature_detected!("avx512f") && std::arch::is_x86_feature_detected!("avx512bw") && std::arch::is_x86_feature_detected!("avx512vl") {
            // SAFETY: the features were detected at runtime.
            return unsafe { avx512(q, k, v, o, p) };
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            // SAFETY: the features were detected at runtime.
            return unsafe { avx2(q, k, v, o, p) };
        }
    }
    keys_body(q, k, v, o, p);
}

/// Every query row against the keys and values given: per row its largest
/// score, the sum of `exp(score - largest)` and the values weighted so.
#[inline(always)]
fn keys_body(q: &[f32], k: &[f32], v: &[f32], o: &mut [f32], Span { t, hd, j0, past, scale }: Span) {
    let rows = q.len() / hd;
    let mut s = [[0f32; KB]; DIRECT_ROWS];
    for r in o.chunks_exact_mut(2 + hd) {
        r.fill(0.0);
        r[0] = f32::NEG_INFINITY;
    }
    for (b, (k, v)) in k.chunks(KB * hd).zip(v.chunks(KB * hd)).enumerate() {
        let (n, j0) = (k.len() / hd, j0 + b * KB);
        for (j, kr) in k.chunks_exact(hd).enumerate() {
            let mut r = 0;
            while r + RG <= rows {
                let d = dots::<RG>(&q[r * hd..], kr);
                (0..RG).for_each(|g| s[r + g][j] = d[g]);
                r += RG;
            }
            while r < rows {
                s[r][j] = dots::<1>(&q[r * hd..], kr)[0];
                r += 1;
            }
        }
        for (r, (s, o)) in s.iter_mut().zip(o.chunks_exact_mut(2 + hd)).enumerate() {
            let seen = (past + r % t + 1).saturating_sub(j0).min(n);
            if seen == 0 {
                continue;
            }
            s[seen..].fill(f32::NEG_INFINITY);
            s[..seen].iter_mut().for_each(|x| *x *= scale);
            let mut most = [f32::NEG_INFINITY; 16];
            for c in s.chunks_exact(16) {
                for (a, &b) in most.iter_mut().zip(c) {
                    *a = a.max(b);
                }
            }
            let top = most.iter().copied().fold(o[0], f32::max);
            let share = exp(o[0] - top);
            let mut sums = [0f32; 16];
            for c in s.chunks_exact_mut(16) {
                for (a, x) in sums.iter_mut().zip(c) {
                    // A key it does not see: exp of a huge negative is 0.
                    let e = if *x == f32::NEG_INFINITY { 0.0 } else { exp(*x - top) };
                    *x = e;
                    *a += e;
                }
            }
            o[1] = if o[1] > 0.0 { o[1] * share } else { 0.0 } + sums.iter().sum::<f32>();
            o[0] = top;
            let o = &mut o[2..];
            if share != 1.0 {
                let share = if share.is_finite() { share } else { 0.0 };
                o.iter_mut().for_each(|o| *o *= share);
            }
            // Four keys a pass over the row: a quarter of its loads and
            // stores.
            for (v, w) in v.chunks(4 * hd).zip(s[..seen].chunks(4)) {
                if let ([a, b, c, d], true) = (w, v.len() == 4 * hd) {
                    let ((v0, v1), (v2, v3)) = (v[..2 * hd].split_at(hd), v[2 * hd..].split_at(hd));
                    for ((((o, x0), x1), x2), x3) in o.iter_mut().zip(v0).zip(v1).zip(v2).zip(v3) {
                        *o = d.mul_add(*x3, c.mul_add(*x2, b.mul_add(*x1, a.mul_add(*x0, *o))));
                    }
                } else {
                    for (w, v) in w.iter().zip(v.chunks_exact(hd)) {
                        for (o, x) in o.iter_mut().zip(v) {
                            *o = w.mul_add(*x, *o);
                        }
                    }
                }
            }
        }
    }
}

/// `G` query rows, one behind the other in `q`, times one key.
#[inline(always)]
fn dots<const G: usize>(q: &[f32], k: &[f32]) -> [f32; G] {
    const L: usize = 32;
    let hd = k.len();
    let mut sums = [[0f32; L]; G];
    let whole = hd / L * L;
    for (c, k) in k.chunks_exact(L).enumerate() {
        for (g, sum) in sums.iter_mut().enumerate() {
            let q = &q[g * hd + c * L..][..L];
            for i in 0..L {
                sum[i] = q[i].mul_add(k[i], sum[i]);
            }
        }
    }
    std::array::from_fn(|g| {
        let tail: f32 = q[g * hd + whole..][..hd - whole].iter().zip(&k[whole..]).map(|(a, b)| a * b).sum();
        sums[g].iter().sum::<f32>() + tail
    })
}

#[derive(Clone, Copy)]
struct Tile {
    r0: usize,
    rows: usize,
    hd: usize,
    kv: usize,
    kvp: usize,
    past: usize,
    scale: f32,
    causal: bool,
}

fn tile(q: &[f32], kt: &[f32], v: &[f32], o: &mut [f32], p: Tile) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: the features were detected at runtime.
            return unsafe { tile_avx512(q, kt, v, o, p) };
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            // SAFETY: the features were detected at runtime.
            return unsafe { tile_avx2(q, kt, v, o, p) };
        }
    }
    tile_body(q, kt, v, o, p);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx2,fma")]
unsafe fn tile_avx512(q: &[f32], kt: &[f32], v: &[f32], o: &mut [f32], p: Tile) {
    tile_body(q, kt, v, o, p);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn tile_avx2(q: &[f32], kt: &[f32], v: &[f32], o: &mut [f32], p: Tile) {
    tile_body(q, kt, v, o, p);
}

/// Widest head the tile keeps in registers / on the stack.
pub const MAX_HEAD_DIM: usize = 256;

/// One query tile against every key block it can see, with the head width
/// a compile-time constant for the common widths.
#[inline(always)]
fn tile_body(q: &[f32], kt: &[f32], v: &[f32], o: &mut [f32], p: Tile) {
    match p.hd {
        64 => body::<64>(q, kt, v, o, p),
        128 => body::<128>(q, kt, v, o, p),
        _ => body::<MAX_HEAD_DIM>(q, kt, v, o, p),
    }
}

/// Rows scored together: one key-block load feeds `RG` rows of FMAs.
const RG: usize = 4;

/// [`tile_body`] for head width `HD` (`MAX_HEAD_DIM`: any width up to it,
/// read at run time).
#[inline(always)]
#[allow(clippy::many_single_char_names, clippy::needless_range_loop)]
fn body<const HD: usize>(q: &[f32], kt: &[f32], v: &[f32], o: &mut [f32], p: Tile) {
    let Tile { r0, rows, kv, kvp, past, scale, causal, .. } = p;
    let hd = if HD == MAX_HEAD_DIM { p.hd } else { HD };
    debug_assert!(hd <= HD);
    let mut m = [f32::NEG_INFINITY; QT];
    let mut l = [0f32; QT];
    let mut s = [[0f32; KB]; QT];
    o.fill(0.0);
    // The tile's last row sees keys up to `past + r0 + rows - 1`.
    let end = if causal { (past + r0 + rows).min(kv) } else { kv };
    let mut j0 = 0;
    while j0 < end {
        let nb = KB.min(end - j0);
        // Scores: S[r][j] = q_r . k_j over a padded key block, RG rows per
        // pass (rows past the tile repeat the last row and are dropped).
        let mut r = 0;
        while r < rows {
            let mut acc = [[0f32; KB]; RG];
            for d in 0..hd {
                let kr: &[f32; KB] = kt[d * kvp + j0..][..KB].try_into().expect("padded key block");
                for g in 0..RG {
                    let qd = q[(r + g).min(rows - 1) * hd + d];
                    for jj in 0..KB {
                        acc[g][jj] = qd.mul_add(kr[jj], acc[g][jj]);
                    }
                }
            }
            for g in 0..RG.min(rows - r) {
                s[r + g] = acc[g];
            }
            r += RG;
        }
        for r in 0..rows {
            let visible = if causal { (past + r0 + r + 1).saturating_sub(j0).min(nb) } else { nb };
            if visible == 0 {
                continue;
            }
            let sr = &mut s[r];
            for x in sr.iter_mut() {
                *x *= scale;
            }
            for x in &mut sr[visible..] {
                *x = f32::NEG_INFINITY;
            }
            let mut lanes = [f32::NEG_INFINITY; 16];
            for c in sr.chunks_exact(16) {
                for (a, &b) in lanes.iter_mut().zip(c) {
                    *a = a.max(b);
                }
            }
            let mx = lanes.iter().copied().fold(m[r], f32::max);
            let corr = exp(m[r] - mx);
            let mut sums = [0f32; 16];
            for c in sr.chunks_exact_mut(16) {
                for (a, x) in sums.iter_mut().zip(c) {
                    // Masked keys: exp of a huge negative is 0 below.
                    let e = if *x == f32::NEG_INFINITY { 0.0 } else { exp(*x - mx) };
                    *x = e;
                    *a += e;
                }
            }
            l[r] = l[r] * corr + sums.iter().sum::<f32>();
            m[r] = mx;
            // O_r = corr * O_r + sum_j P[r][j] * V_j, the row held locally.
            let mut oa = [0f32; HD];
            let or = &mut o[r * hd..][..hd];
            for (a, &x) in oa[..hd].iter_mut().zip(or.iter()) {
                *a = x * corr;
            }
            for (jj, &pj) in sr[..visible].iter().enumerate() {
                let vr = &v[(j0 + jj) * hd..][..hd];
                for (a, &vv) in oa[..hd].iter_mut().zip(vr) {
                    *a = pj.mul_add(vv, *a);
                }
            }
            or.copy_from_slice(&oa[..hd]);
        }
        j0 += nb;
    }
    for r in 0..rows {
        let inv = if l[r] > 0.0 { 1.0 / l[r] } else { 0.0 };
        for x in &mut o[r * hd..][..hd] {
            *x *= inv;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference(q: &[f32], k: &[f32], v: &[f32], [b, nh, t, hd]: [usize; 4], [nkv, kv]: [usize; 2], scale: f32, causal: bool) -> Vec<f64> {
        let group = nh / nkv;
        let past = kv - t;
        let mut out = vec![0f64; b * nh * t * hd];
        for bi in 0..b {
            for h in 0..nh {
                let kh = bi * nkv + h / group;
                for i in 0..t {
                    let vis = if causal { past + i + 1 } else { kv };
                    let qr = &q[((bi * nh + h) * t + i) * hd..][..hd];
                    let sc: Vec<f64> = (0..vis)
                        .map(|j| qr.iter().zip(&k[(kh * kv + j) * hd..][..hd]).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum::<f64>() * f64::from(scale))
                        .collect();
                    let mx = sc.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let w: Vec<f64> = sc.iter().map(|x| (x - mx).exp()).collect();
                    let den: f64 = w.iter().sum();
                    for d in 0..hd {
                        out[((bi * nh + h) * t + i) * hd + d] = w.iter().enumerate().map(|(j, wj)| wj * f64::from(v[(kh * kv + j) * hd + d])).sum::<f64>() / den;
                    }
                }
            }
        }
        out
    }

    fn data(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(2_654_435_761).max(1);
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                #[allow(clippy::cast_precision_loss)]
                let u = s as f32 / u32::MAX as f32;
                u.mul_add(4.0, -2.0)
            })
            .collect()
    }

    #[test]
    fn matches_exact_softmax_causal_and_full() {
        for &(b, nh, nkv, t, kv, hd, causal) in &[
            (1, 4, 2, 70, 70, 64, true),
            (1, 6, 1, 37, 101, 128, true),
            (1, 2, 2, 9, 9, 96, true),
            (1, 4, 2, 33, 200, 32, true),
            (2, 2, 1, 1, 130, 16, false),
            (1, 12, 2, 1, 700, 128, true),
            (1, 4, 4, 9, 90, 40, true),
            (1, 6, 3, 5, 5, 8, false),
            (1, 12, 2, 2, 1503, 128, true),
            (1, 16, 16, 1, 1000, 128, true),
            (2, 6, 2, 3, 900, 40, true),
        ] {
            let q = data(b * nh * t * hd, 1);
            let k = data(b * nkv * kv * hd, 2);
            let v = data(b * nkv * kv * hd, 3);
            let scale = 1.0 / (hd as f32).sqrt();
            let run = || attend_host(&q, (&k, kv), (&v, kv), [b, nh, t, hd], [nkv, kv], scale, causal);
            let got = run();
            // However it is cut into tasks.
            for _ in 0..4 {
                let err = run().iter().zip(&got).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                assert!(err < 1e-5, "another cut: {err}");
            }
            let want = reference(&q, &k, &v, [b, nh, t, hd], [nkv, kv], scale, causal);
            let err = got.iter().zip(&want).map(|(&g, &w)| (f64::from(g) - w).abs()).fold(0f64, f64::max);
            assert!(err < 2e-5, "shape {:?}: max err {err}", (b, nh, nkv, t, kv, hd, causal));
        }
    }

    /// Rows appended a few at a time are the rows appended at once, for a
    /// cache with one holder, one that is also held elsewhere, and one cut
    /// back; attention reads it where it is.
    /// The raced task size, the thread count and the team change no bit.
    #[test]
    fn the_cut_changes_no_bit() {
        let hd = 64;
        for (nh, nkv, kv) in [(32, 8, 129), (12, 2, 700), (16, 16, 65), (8, 1, 2500)] {
            let (q, k, v) = (data(nh * hd, 3), data(nkv * kv * hd, 4), data(nkv * kv * hd, 5));
            let run = || attend_host(&q, (&k, kv), (&v, kv), [1, nh, 1, hd], [nkv, kv], 0.125, true);
            let want = run();
            for threads in [1, 3, 8] {
                // The race takes its arms in turn.
                rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(|| {
                    assert!((0..8).all(|_| run() == want), "{nh}/{nkv} heads, {kv} keys, {threads} threads");
                });
            }
        }
    }

    #[test]
    fn an_appended_cache_is_the_concatenation() {
        let device = crate::backend::cpu_device();
        let t = |n: usize, seed: u32| Tensor::<1>::from_data(burn::tensor::TensorData::new(data(2 * 3 * n * 4, seed), [2 * 3 * n * 4]), &device).reshape([2, 3, n, 4]);
        let flat = |x: &Tensor<4>| x.clone().cast(DType::F32).into_data().try_into_vec::<f32>().unwrap();
        for dtype in [DType::F32, DType::F16] {
            // Heads and rows swapped, as the projections come.
            let mut want = t(5, 1).cast(dtype);
            let mut got = want.clone();
            let (mut held, mut kept) = (None, 0);
            for i in 0..200u32 {
                let new = t(1 + i as usize % 3, i + 2).cast(dtype);
                want = Tensor::cat(vec![want, new.clone()], 2);
                got = append(got, new.swap_dims(1, 2).swap_dims(1, 2));
                if i == 50 {
                    held = Some((got.clone(), flat(&got)));
                    // Room made ahead changes no value, the holder's neither.
                    got = reserve(got, 300);
                }
                if i == 120 {
                    (want, got) = (want.narrow(2, 0, 90), got.narrow(2, 0, 90));
                }
                if i % 40 == 0 {
                    assert_eq!(flat(&got), flat(&want), "after {i}");
                    kept += 1;
                }
            }
            assert_eq!((flat(&got), kept), (flat(&want), 5));
            let (held, was) = held.unwrap();
            assert_eq!(flat(&held), was, "another holder's cache is not written to");
            let q = t(1, 77).cast(dtype);
            let out = |c: &Tensor<4>| flat(&attention(q.clone(), c.clone(), c.clone(), 0.5, true));
            assert_eq!(out(&got), out(&want));
        }
    }

    /// Rough, in process: a decode step's attention over 28 layers of cache.
    #[test]
    #[ignore = "benchmark"]
    fn direct_hot() {
        for (nh, nkv, hd) in [(12, 2, 128), (16, 16, 128)] {
            for kv in [128usize, 512, 1500, 4096] {
                let layers: Vec<_> = (0..28).map(|l| (data(nkv * kv * hd, l + 2), data(nkv * kv * hd, l + 50))).collect();
                let q = data(nh * hd, 1);
                let mut ms: Vec<f64> = (0..60)
                    .map(|_| {
                        crate::flex::team::scoped(|| {
                            let t = std::time::Instant::now();
                            for (k, v) in &layers {
                                std::hint::black_box(attend_host(&q, (k, kv), (v, kv), [1, nh, 1, hd], [nkv, kv], 0.09, true));
                            }
                            t.elapsed().as_secs_f64() * 1e3
                        })
                    })
                    .skip(20)
                    .collect();
                ms.sort_by(f64::total_cmp);
                println!("{nh} heads over {nkv}, {kv} keys, 28 layers: p10 {:.2} ms, median {:.2} ms", ms[4], ms[20]);
            }
        }
    }
}
