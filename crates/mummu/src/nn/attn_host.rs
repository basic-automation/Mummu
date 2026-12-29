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

#![allow(clippy::needless_range_loop)]

use burn::backend::tensor::FloatTensor;
use burn::backend::{Backend, Flex, backend_extension};
use burn::tensor::{DType, Tensor};
use rayon::prelude::*;

use super::cell::{self, Cell, LANES};
use super::attention::Sight;
use crate::flex::elementwise::{exp, tanh};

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
/// `[b, nh, t, hd]` in `q`'s dtype, each row over the keys `sight` gives
/// it (row `i` is at `kv - t + i`). An f16 cache is read as it is, and an
/// e4m3 cache (codes in a `U8` tensor) as its codes: its per-head scales
/// are the caller's to fold into `q` and the result, which is where a
/// scalar a head belongs.
///
/// # Panics
///
/// If `nh` is not a multiple of `nkv` or `kv < t` under a causal `sight`.
pub fn attention(q: Tensor<4>, k: Tensor<4>, v: Tensor<4>, scale: f32, sight: Sight) -> Tensor<4> {
    let dt = q.dtype();
    let [_, nh, t, _] = q.dims();
    let [_, nkv, kv, _] = k.dims();
    assert!(nkv >= 1 && nh.is_multiple_of(nkv), "host attention: {nh} heads over {nkv} kv heads");
    assert!(!sight.causal || kv >= t, "host attention: causal with fewer keys ({kv}) than queries ({t})");
    let f = |x: Tensor<4>| x.cast(DType::F32).into_dispatch();
    let stored = matches!((k.dtype(), v.dtype()), (DType::F16, DType::F16) | (DType::U8, DType::U8));
    let (k, v) = if stored { (k.into_dispatch(), v.into_dispatch()) } else { (f(k), f(v)) };
    Tensor::<4>::from_dispatch(<burn::backend::Dispatch as HostAttnOps>::host_attention(f(q), k, v, scale, sight)).cast(dt)
}

/// [`attention`] over e4m3 `U8` code tensors (`Tensor<4, Int>`).
pub fn attention_codes(
    q: Tensor<4>,
    k: Tensor<4, burn::tensor::Int>,
    v: Tensor<4, burn::tensor::Int>,
    scale: f32,
    sight: Sight,
) -> Tensor<4> {
    let dt = q.dtype();
    let f = |t: Tensor<4>| t.cast(DType::F32).into_dispatch();
    Tensor::<4>::from_dispatch(<burn::backend::Dispatch as HostAttnOps>::host_attention_codes(
        f(q),
        k.into_dispatch(),
        v.into_dispatch(),
        scale,
        sight,
    ))
    .cast(dt)
}

#[backend_extension(Flex)]
/// The tiled attention over the host tensors' own buffers: the KV cache is
/// read in place (it is shared with the cache entry, so taking its data
/// would copy every cached key and value on every step).
pub trait HostAttnOps: Backend {
    /// [`attention`] in f32, over keys and values in f32, f16 or e4m3.
    fn host_attention(q: FloatTensor<Self>, k: FloatTensor<Self>, v: FloatTensor<Self>, scale: f32, sight: Sight) -> FloatTensor<Self>;
    /// [`attention_codes`] in f32, over e4m3 `U8` codes.
    fn host_attention_codes(q: FloatTensor<Self>, k: burn::backend::tensor::IntTensor<Self>, v: burn::backend::tensor::IntTensor<Self>, scale: f32, sight: Sight) -> FloatTensor<Self>;
    /// [`append`] of the same dtype, f32, f16 or e4m3 codes.
    fn host_append(past: FloatTensor<Self>, new: FloatTensor<Self>) -> FloatTensor<Self>;
    /// [`reserve`] in f32, f16 or e4m3 codes.
    fn host_reserve(past: FloatTensor<Self>, rows: usize) -> FloatTensor<Self>;
    /// [`halved`].
    fn host_halved(x: FloatTensor<Self>, rows: usize) -> FloatTensor<Self>;
    /// [`quantized`]: `x` as e4m3 codes at `scales` a head.
    fn host_quantized(x: FloatTensor<Self>, scales: FloatTensor<Self>, rows: usize) -> burn::backend::tensor::IntTensor<Self>;
    /// [`append_quantized`]: `new` encoded at `scales` a head, appended.
    fn host_append_quantized(past: burn::backend::tensor::IntTensor<Self>, new: FloatTensor<Self>, scales: FloatTensor<Self>) -> burn::backend::tensor::IntTensor<Self>;
    /// [`dequantized`]: codes at `scales` a head, in f32.
    fn host_dequantized(codes: burn::backend::tensor::IntTensor<Self>, scales: FloatTensor<Self>) -> FloatTensor<Self>;
}

mod flex_impl {
    use burn::backend::Flex;
    use burn::backend::tensor::FloatTensor;
    use burn::tensor::{DType, TensorData, f16};
    use burn_flex::{FlexTensor, Layout};

    use super::Sight;

    /// Fewest rows of room a new cache has.
    const MIN_ROOM: usize = 64;

    /// The rows each head of `x` `[b, heads, rows, hd]` has room for, when
    /// its heads lie one after another ([`super::append`]).
    fn heads(x: &FlexTensor) -> Option<usize> {
        let [b, n, rows, hd]: [usize; 4] = x.layout().shape().dims();
        let s: Vec<usize> = x.layout().strides().iter().map(|&s| usize::try_from(s).ok()).collect::<Option<_>>()?;
        let cap = if n > 1 { s[1] / hd } else { rows };
        let whole = (hd < 2 || s[3] == 1) && (rows < 2 || s[2] == hd) && (n < 2 || (s[1] == cap * hd && cap >= rows)) && (b < 2 || s[0] == n * cap * hd);
        whole.then_some(cap)
    }

    impl super::HostAttnOps for Flex {
        fn host_attention(q: FloatTensor<Self>, k: FloatTensor<Self>, v: FloatTensor<Self>, scale: f32, sight: Sight) -> FloatTensor<Self> {
            let q = q.to_contiguous();
            let k = if heads(&k).is_some() { k } else { k.to_contiguous() };
            let v = if heads(&v).is_some() { v } else { v.to_contiguous() };
            let dims: [usize; 4] = q.layout().shape().dims();
            let [_, nkv, kv, _]: [usize; 4] = k.layout().shape().dims();
            let qs = q.as_slice::<f32>().expect("contiguous f32");
            let (kc, vc) = (heads(&k).expect("whole heads"), heads(&v).expect("whole heads"));
            let (k0, v0) = (k.layout().start_offset(), v.layout().start_offset());
            let out = if k.dtype() == DType::F16 {
                super::attend_host(qs, (&k.storage::<f16>()[k0..], kc), (&v.storage::<f16>()[v0..], vc), dims, [nkv, kv], scale, sight)
            } else if k.dtype() == DType::U8 {
                super::attend_host(qs, (&k.storage::<u8>()[k0..], kc), (&v.storage::<u8>()[v0..], vc), dims, [nkv, kv], scale, sight)
            } else {
                super::attend_host(qs, (&k.storage::<f32>()[k0..], kc), (&v.storage::<f32>()[v0..], vc), dims, [nkv, kv], scale, sight)
            };
            FlexTensor::from_data(TensorData::new(out, dims))
        }

        fn host_halved(x: FloatTensor<Self>, rows: usize) -> FloatTensor<Self> {
            let dims @ [b, n, have, hd]: [usize; 4] = x.layout().shape().dims();
            let cap = roomy(rows.max(have));
            let mut buf = FlexTensor::zeros([b, n, cap, hd].into(), DType::F16);
            // A cache with room is read where it is.
            let (x, from) = match heads(&x) {
                Some(from) => (x, from),
                None => (x.to_contiguous(), have),
            };
            let old = &x.storage::<f32>()[x.layout().start_offset()..];
            let to = buf.try_storage_mut::<f16>().expect("a fresh buffer");
            for h in 0..b * n {
                super::cell::narrow(&old[h * from * hd..][..have * hd], &mut to[h * cap * hd..][..have * hd]);
            }
            buf.with_layout(spaced(dims, cap))
        }

        fn host_append(past: FloatTensor<Self>, new: FloatTensor<Self>) -> FloatTensor<Self> {
            match past.dtype() {
                DType::F16 => append_f16(past, &new),
                DType::U8 => append_u8(past, &new),
                _ => append_f32(past, &new),
            }
        }

        fn host_reserve(past: FloatTensor<Self>, rows: usize) -> FloatTensor<Self> {
            if past.layout().shape()[2] >= rows {
                return past;
            }
            match past.dtype() {
                DType::F16 => grow_f16(past, rows, roomy(rows)).0,
                DType::U8 => grow_u8(past, rows, roomy(rows)).0,
                _ => grow_f32(past, rows, roomy(rows)).0,
            }
        }

        fn host_attention_codes(q: FloatTensor<Self>, k: burn::backend::tensor::IntTensor<Self>, v: burn::backend::tensor::IntTensor<Self>, scale: f32, sight: Sight) -> FloatTensor<Self> {
            Self::host_attention(q, k, v, scale, sight)
        }

        fn host_quantized(x: FloatTensor<Self>, scales: FloatTensor<Self>, rows: usize) -> burn::backend::tensor::IntTensor<Self> {
            let dims @ [b, n, have, hd]: [usize; 4] = x.layout().shape().dims();
            let cap = roomy(rows.max(have));
            let mut buf = FlexTensor::zeros([b, n, cap, hd].into(), DType::U8);
            let (x, from) = match heads(&x) {
                Some(from) => (x, from),
                None => (x.to_contiguous(), have),
            };
            let scales = scales.to_contiguous();
            let scales = scales.as_slice::<f32>().expect("contiguous f32 scales");
            let to = buf.try_storage_mut::<u8>().expect("a fresh buffer");
            encode(&x, from, have, hd, scales, to, cap);
            buf.with_layout(spaced(dims, cap))
        }

        fn host_append_quantized(past: burn::backend::tensor::IntTensor<Self>, new: FloatTensor<Self>, scales: FloatTensor<Self>) -> burn::backend::tensor::IntTensor<Self> {
            let [b, n, rows, hd]: [usize; 4] = past.layout().shape().dims();
            let t = new.layout().shape()[2];
            let all = rows + t;
            let new = new.to_contiguous();
            let scales = scales.to_contiguous();
            let scales = scales.as_slice::<f32>().expect("contiguous f32 scales");
            let (mut to, cap) = grow_u8(past, all, roomy(all));
            let slots = to.try_storage_mut::<u8>().expect("a cache of its own");
            // The new rows land behind each head's cached ones, encoded
            // at the head's scale (past it, they saturate).
            let mut room = vec![0u8; b * n * t * hd];
            encode(&new, t, t, hd, scales, &mut room, t);
            for (h, src) in room.chunks_exact((t * hd).max(1)).enumerate() {
                slots[(h * cap + rows) * hd..][..t * hd].copy_from_slice(src);
            }
            to.with_layout(spaced([b, n, all, hd], cap))
        }

        fn host_dequantized(codes: burn::backend::tensor::IntTensor<Self>, scales: FloatTensor<Self>) -> FloatTensor<Self> {
            let dims @ [b, n, rows, hd]: [usize; 4] = codes.layout().shape().dims();
            let (codes, from) = match heads(&codes) {
                Some(from) => (codes, from),
                None => (codes.to_contiguous(), rows),
            };
            let scales = scales.to_contiguous();
            let scales = scales.as_slice::<f32>().expect("contiguous f32 scales");
            let old = &codes.storage::<u8>()[codes.layout().start_offset()..];
            let mut out = vec![0f32; b * n * rows * hd];
            for h in 0..b * n {
                let (src, dst) = (&old[h * from * hd..][..rows * hd], &mut out[h * rows * hd..][..rows * hd]);
                for (d, &c) in dst.iter_mut().zip(src) {
                    *d = super::cell::e4m3_decode(c) * scales[h];
                }
            }
            FlexTensor::from_data(TensorData::new(out, dims))
        }
    }

    /// `x`'s heads (each `from` rows of room, `have` filled) as e4m3
    /// codes in `to` (each head `cap` rows of room), at `scales` a head.
    fn encode(x: &FlexTensor, from: usize, have: usize, hd: usize, scales: &[f32], to: &mut [u8], cap: usize) {
        let heads = scales.len();
        let at = x.layout().start_offset();
        let put = |h: usize, src: &[f32], to: &mut [u8]| {
            let by = 1.0 / scales[h];
            for (d, &v) in to[h * cap * hd..][..have * hd].iter_mut().zip(src) {
                *d = super::cell::e4m3_encode(v * by);
            }
        };
        if x.dtype() == DType::F16 {
            let old = &x.storage::<f16>()[at..];
            let mut row = vec![0f32; have * hd];
            for h in 0..heads {
                for (d, &v) in row.iter_mut().zip(&old[h * from * hd..][..have * hd]) {
                    *d = v.to_f32();
                }
                put(h, &row, to);
            }
        } else {
            let old = &x.storage::<f32>()[at..];
            for h in 0..heads {
                put(h, &old[h * from * hd..][..have * hd], to);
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
    append_rows!(append_f32, grow_f32: f32, append_f16, grow_f16: f16, append_u8, grow_u8: u8);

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

/// `x` (f32) as an f16 cache with room for `rows` rows in all.
pub fn halved(x: Tensor<4>, rows: usize) -> Tensor<4> {
    Tensor::from_dispatch(<burn::backend::Dispatch as HostAttnOps>::host_halved(x.into_dispatch(), rows))
}

/// The scales of an e4m3 cache as a tensor for the host ops.
fn scales_tensor(scales: &[f32], device: &burn::tensor::Device) -> burn::backend::tensor::FloatTensor<burn::backend::Dispatch> {
    burn::tensor::Tensor::<1>::from_data(burn::tensor::TensorData::new(scales.to_vec(), [scales.len()]), device).into_dispatch()
}

/// `x` (f32 or f16) as an e4m3 cache — codes in a `U8` tensor — at
/// `scales` a head (`b * nkv` of them), with room for `rows` rows.
pub fn quantized(x: Tensor<4>, scales: &[f32], rows: usize) -> Tensor<4, burn::tensor::Int> {
    let scales = scales_tensor(scales, &x.device());
    Tensor::from_dispatch(<burn::backend::Dispatch as HostAttnOps>::host_quantized(x.into_dispatch(), scales, rows))
}

/// `new` encoded at `scales` a head and appended to the e4m3 cache
/// `past`, into the room behind its rows where it is uniquely held.
pub fn append_quantized(past: Tensor<4, burn::tensor::Int>, new: Tensor<4>, scales: &[f32]) -> Tensor<4, burn::tensor::Int> {
    let scales = scales_tensor(scales, &past.device());
    Tensor::from_dispatch(<burn::backend::Dispatch as HostAttnOps>::host_append_quantized(past.into_dispatch(), new.into_dispatch(), scales))
}

/// An e4m3 cache's values in f32, at `scales` a head: what every path
/// that does not read codes where they lie attends over.
pub fn dequantized(codes: Tensor<4, burn::tensor::Int>, scales: &[f32]) -> Tensor<4> {
    let scales = scales_tensor(scales, &codes.device());
    Tensor::from_dispatch(<burn::backend::Dispatch as HostAttnOps>::host_dequantized(codes.into_dispatch(), scales))
}

/// Host body of [`attention`] over row-major slices; `k` and `v` come with
/// the rows each of their heads has room for (`kv` of them filled).
#[must_use]
pub(super) fn attend_host<T: Cell>(
    q: &[f32],
    (k, k_cap): (&[T], usize),
    (v, v_cap): (&[T], usize),
    [b, nh, t, hd]: [usize; 4],
    [nkv, kv]: [usize; 2],
    scale: f32,
    sight: Sight,
) -> Vec<f32> {
    let group = nh / nkv;
    let past = kv - t.min(kv);
    // Key rows of the transpose below, padded to whole key blocks so the
    // score loop has a fixed trip count (its accumulators stay in registers).
    let kvp = kv.next_multiple_of(KB);
    if t * group < DIRECT_ROWS {
        return attend_direct(q, (k, k_cap), (v, v_cap), [b, nh, t, hd], [nkv, kv], scale, sight);
    }
    // K transposed per KV head, `[b, nkv, hd, kv]`: the score loop then
    // runs along contiguous keys (vectorises over a key block).
    let mut kt = vec![0f32; b * nkv * hd * kvp];
    kt.par_chunks_mut(hd * kvp).enumerate().for_each(|(bh, dst)| {
        turn(&k[bh * k_cap * hd..][..kv * hd], dst, hd, kvp);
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
            tile(&qh[r0 * hd..][..rows * hd], kth, vh, ot, Tile { r0, rows, hd, kv, kvp, past, scale, sight });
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
fn attend_direct<T: Cell>(
    q: &[f32],
    (k, k_cap): (&[T], usize),
    (v, v_cap): (&[T], usize),
    [b, nh, t, hd]: [usize; 4],
    [nkv, kv]: [usize; 2],
    scale: f32,
    sight: Sight,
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
                let p = Span { t, hd, j0, kv, scale, sight };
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
    let shape = crate::flex::grain::Shape { out: b * nh * t * hd, bytes: heads * kv.next_power_of_two() * hd * 2 * size_of::<T>(), rows: 1 };
    crate::flex::grain::raced(shape, threads, |each| run(each * threads))
}

/// Keys `j0..` of one KV head for [`keys`].
#[derive(Clone, Copy)]
struct Span {
    /// Consecutive query rows of a head, the last ones of `kv`.
    t: usize,
    hd: usize,
    j0: usize,
    kv: usize,
    scale: f32,
    sight: Sight,
}

/// Runs `$body::<T, ISA>` built for the widest instructions this CPU has.
macro_rules! widest {
    ($(#[$m:meta])* fn $name:ident($($a:ident: $t:ty),*) = $body:ident) => {
        $(#[$m])*
        fn $name<T: Cell>($($a: $t),*) {
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx2,fma,f16c")]
                unsafe fn avx512<T: Cell>($($a: $t),*) {
                    $body::<T, { cell::AVX512 }>($($a),*);
                }
                #[target_feature(enable = "avx2,fma,f16c")]
                unsafe fn avx2<T: Cell>($($a: $t),*) {
                    $body::<T, { cell::F16C }>($($a),*);
                }
                let avx2_too = std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") && std::arch::is_x86_feature_detected!("f16c");
                if avx2_too && std::arch::is_x86_feature_detected!("avx512f") && std::arch::is_x86_feature_detected!("avx512bw") && std::arch::is_x86_feature_detected!("avx512vl") {
                    // SAFETY: the features were detected at runtime.
                    return unsafe { avx512::<T>($($a),*) };
                }
                if avx2_too {
                    // SAFETY: the features were detected at runtime.
                    return unsafe { avx2::<T>($($a),*) };
                }
            }
            $body::<T, { cell::BASE }>($($a),*);
        }
    };
}

widest! {
    /// One head's keys `[kv, hd]` to `[hd, kvp]`.
    fn turn(k: &[T], to: &mut [f32], hd: usize, kvp: usize) = turn_body
}

#[inline(always)]
fn turn_body<T: Cell, const ISA: u8>(k: &[T], to: &mut [f32], hd: usize, kvp: usize) {
    let mut row = [0f32; MAX_HEAD_DIM];
    for (j, k) in k.chunks_exact(hd).enumerate() {
        // SAFETY: `widest` detected what `ISA` names.
        let k = unsafe { T::widen::<ISA>(k, &mut row) };
        for (d, &k) in k.iter().enumerate() {
            to[d * kvp + j] = k;
        }
    }
}

widest! {
    fn keys(q: &[f32], k: &[T], v: &[T], o: &mut [f32], p: Span) = keys_body
}

/// Every query row against the keys and values given: per row its largest
/// score, the sum of `exp(score - largest)` and the values weighted so.
#[inline(always)]
fn keys_body<T: Cell, const ISA: u8>(q: &[f32], k: &[T], v: &[T], o: &mut [f32], Span { t, hd, j0, kv, scale, sight }: Span) {
    let rows = q.len() / hd;
    let keys = k.len() / hd;
    let part = 2 + hd;
    let mut s = [[0f32; KB]; DIRECT_ROWS];
    for r in 0..rows {
        o[r * part..][..part].fill(0.0);
        o[r * part] = f32::NEG_INFINITY;
    }
    for b in 0..keys.div_ceil(KB) {
        let at = b * KB;
        let n = KB.min(keys - at);
        for j in 0..n {
            let kr = &k[(at + j) * hd..][..hd];
            let mut r = 0;
            while r + RG <= rows {
                let d = dots::<T, ISA, RG, 2>(&q[r * hd..], kr);
                for g in 0..RG {
                    s[r + g][j] = d[g];
                }
                r += RG;
            }
            while r < rows {
                s[r][j] = dots::<T, ISA, 1, 4>(&q[r * hd..], kr)[0];
                r += 1;
            }
        }
        for r in 0..rows {
            let seen = within(sight.keys(kv - t.min(kv) + r % t, kv), j0 + at, n);
            if !seen.is_empty() {
                let o = &mut o[r * part..][..part];
                let (top, sum, share) = soften(&mut s[r], &seen, scale, sight.cap, o[0]);
                (o[0], o[1]) = (top, if o[1] > 0.0 { o[1] * share } else { 0.0 } + sum);
                weigh::<T, ISA>(&mut o[2..], share, &v[at * hd..], &s[r], seen.end);
            }
        }
    }
}

// The kernels' inner loops count and index: the iterator adapters are not
// inlined into code built for other instructions than their own, and a call
// in here costs more than the work does.

/// Of `keys`, those of the block of `n` that starts at `at`, counted in it.
#[inline(always)]
fn within(keys: std::ops::Range<usize>, at: usize, n: usize) -> std::ops::Range<usize> {
    let to = keys.end.saturating_sub(at).min(n);
    keys.start.saturating_sub(at).min(to)..to
}

/// The `seen` of a block's scores, scaled and capped, to `exp(score - top)`
/// (the others to 0), where `top` is the largest so far, `before` that of the
/// blocks before. Returns it, the new weights' sum, and what weights
/// relative to `before` are to be multiplied by.
#[inline(always)]
fn soften(s: &mut [f32; KB], seen: &std::ops::Range<usize>, scale: f32, cap: Option<f32>, before: f32) -> (f32, f32, f32) {
    for j in 0..KB {
        s[j] *= scale;
    }
    if let Some(cap) = cap {
        let by = 1.0 / cap;
        for j in 0..KB {
            s[j] = cap * tanh(s[j] * by);
        }
    }
    for j in 0..KB {
        s[j] = if j >= seen.start && j < seen.end { s[j] } else { f32::NEG_INFINITY };
    }
    let mut most = [f32::NEG_INFINITY; LANES];
    for c in 0..KB / LANES {
        for i in 0..LANES {
            most[i] = most[i].max(s[c * LANES + i]);
        }
    }
    let mut top = before;
    for i in 0..LANES {
        top = top.max(most[i]);
    }
    let mut sums = [0f32; LANES];
    for c in 0..KB / LANES {
        for i in 0..LANES {
            let x = s[c * LANES + i];
            // A key it does not see: exp of a huge negative is 0.
            let e = if x == f32::NEG_INFINITY { 0.0 } else { exp(x - top) };
            s[c * LANES + i] = e;
            sums[i] += e;
        }
    }
    let share = exp(before - top);
    (top, across(sums), if share.is_finite() { share } else { 0.0 })
}

/// `o = share · o + Σ w[j] · v[j]` over the first `seen` keys, four a pass
/// over the row: a quarter of its loads and stores.
#[inline(always)]
fn weigh<T: Cell, const ISA: u8>(o: &mut [f32], share: f32, v: &[T], w: &[f32; KB], seen: usize) {
    let hd = o.len();
    if share != 1.0 {
        for d in 0..hd {
            o[d] *= share;
        }
    }
    let fours = seen / 4;
    for j in 0..fours {
        add::<T, ISA, 4>(o, &v[4 * j * hd..][..4 * hd], [w[4 * j], w[4 * j + 1], w[4 * j + 2], w[4 * j + 3]]);
    }
    for j in 4 * fours..seen {
        add::<T, ISA, 1>(o, &v[j * hd..][..hd], [w[j]]);
    }
}

/// `x[at..at + LANES]`.
#[inline(always)]
fn lanes_at<T>(x: &[T], at: usize) -> &[T; LANES] {
    let x = &x[at..][..LANES];
    // SAFETY: as many as the slice holds.
    unsafe { &*x.as_ptr().cast() }
}

/// `o += Σ w[i] · v[i]`, the `N` rows of `v` one behind the other.
#[inline(always)]
fn add<T: Cell, const ISA: u8, const N: usize>(o: &mut [f32], v: &[T], w: [f32; N]) {
    let hd = o.len();
    let whole = hd / LANES * LANES;
    let mut at = 0;
    while at < whole {
        let mut sum = *lanes_at(o, at);
        for n in 0..N {
            // SAFETY: `widest` detected what `ISA` names.
            unsafe { sum = cell::mul_add::<ISA>(&[w[n]; LANES], &T::lanes::<ISA>(lanes_at(v, n * hd + at)), &sum) };
        }
        o[at..][..LANES].copy_from_slice(&sum);
        at += LANES;
    }
    for d in whole..hd {
        for n in 0..N {
            o[d] = w[n].mul_add(v[n * hd + d].one(), o[d]);
        }
    }
}

/// `G` query rows, one behind the other in `q`, times one key, in `A`
/// registers' worth of partial sums a row: as many as keep the multipliers
/// busy while one waits for its last sum.
#[inline(always)]
fn dots<T: Cell, const ISA: u8, const G: usize, const A: usize>(q: &[f32], k: &[T]) -> [f32; G] {
    let hd = k.len();
    let q = &q[..G * hd];
    let whole = hd / LANES;
    let mut sums = [[[0f32; LANES]; A]; G];
    let mut c = 0;
    while c < whole {
        for a in 0..A {
            if c + a < whole {
                // SAFETY: `widest` detected what `ISA` names.
                let k = unsafe { T::lanes::<ISA>(lanes_at(k, (c + a) * LANES)) };
                for g in 0..G {
                    // SAFETY: as above.
                    sums[g][a] = unsafe { cell::mul_add::<ISA>(lanes_at(q, g * hd + (c + a) * LANES), &k, &sums[g][a]) };
                }
            }
        }
        c += A;
    }
    let mut out = [0f32; G];
    for g in 0..G {
        let mut all = sums[g][0];
        for a in 1..A {
            for i in 0..LANES {
                all[i] += sums[g][a][i];
            }
        }
        out[g] = across(all);
        for d in whole * LANES..hd {
            out[g] = q[g * hd + d].mul_add(k[d].one(), out[g]);
        }
    }
    out
}

/// The sum of a register, by halves: in order it is a chain of 16 additions
/// that each wait for the one before.
#[inline(always)]
fn across(mut x: [f32; LANES]) -> f32 {
    for i in 0..8 {
        x[i] += x[i + 8];
    }
    for i in 0..4 {
        x[i] += x[i + 4];
    }
    (x[0] + x[2]) + (x[1] + x[3])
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
    sight: Sight,
}

widest! {
    fn tile(q: &[f32], kt: &[f32], v: &[T], o: &mut [f32], p: Tile) = tile_body
}

/// Widest head the tile keeps in registers / on the stack.
pub const MAX_HEAD_DIM: usize = 256;

/// One query tile against every key block it can see, with the head width
/// a compile-time constant for the common widths.
#[inline(always)]
fn tile_body<T: Cell, const ISA: u8>(q: &[f32], kt: &[f32], v: &[T], o: &mut [f32], p: Tile) {
    match p.hd {
        64 => body::<T, ISA, 64>(q, kt, v, o, p),
        128 => body::<T, ISA, 128>(q, kt, v, o, p),
        _ => body::<T, ISA, MAX_HEAD_DIM>(q, kt, v, o, p),
    }
}

/// Rows scored together: one key-block load feeds `RG` rows of FMAs.
const RG: usize = 4;

/// [`tile_body`] for head width `HD` (`MAX_HEAD_DIM`: any width up to it,
/// read at run time).
#[inline(always)]
#[allow(clippy::many_single_char_names)]
fn body<T: Cell, const ISA: u8, const HD: usize>(q: &[f32], kt: &[f32], v: &[T], o: &mut [f32], p: Tile) {
    let Tile { r0, rows, kv, kvp, past, scale, sight, .. } = p;
    let hd = if HD == MAX_HEAD_DIM { p.hd } else { HD };
    debug_assert!(hd <= HD);
    let mut m = [f32::NEG_INFINITY; QT];
    let mut l = [0f32; QT];
    let mut s = [[0f32; KB]; QT];
    // A block's values, widened once for all the tile's rows.
    let mut wide = if T::PLAIN { Vec::new() } else { vec![0f32; KB * hd] };
    o.fill(0.0);
    // The tile's last row sees keys up to `past + r0 + rows - 1`.
    let end = sight.keys(past + r0 + rows - 1, kv).end;
    // Whole blocks before what its first row sees are nobody's.
    let mut j0 = sight.keys(past + r0, kv).start / KB * KB;
    while j0 < end {
        let nb = KB.min(end - j0);
        // SAFETY: `widest` detected what `ISA` names.
        let vb = unsafe { T::widen::<ISA>(&v[j0 * hd..][..nb * hd], &mut wide) };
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
            let seen = within(sight.keys(past + r0 + r, kv), j0, nb);
            if seen.is_empty() {
                continue;
            }
            let (top, sum, share) = soften(&mut s[r], &seen, scale, sight.cap, m[r]);
            (m[r], l[r]) = (top, l[r] * share + sum);
            weigh::<f32, ISA>(&mut o[r * hd..][..hd], share, vb, &s[r], seen.end);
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

    fn reference(q: &[f32], k: &[f32], v: &[f32], [b, nh, t, hd]: [usize; 4], [nkv, kv]: [usize; 2], scale: f32, sight: Sight) -> Vec<f64> {
        let group = nh / nkv;
        let past = kv - t;
        let mut out = vec![0f64; b * nh * t * hd];
        for bi in 0..b {
            for h in 0..nh {
                let kh = bi * nkv + h / group;
                for i in 0..t {
                    // Written out, not asked of `Sight::keys`.
                    let vis = if sight.causal { past + i + 1 } else { kv };
                    let from = sight.window.map_or(0, |w| if vis > w { vis - w } else { 0 });
                    let qr = &q[((bi * nh + h) * t + i) * hd..][..hd];
                    let sc: Vec<f64> = (from..vis)
                        .map(|j| qr.iter().zip(&k[(kh * kv + j) * hd..][..hd]).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum::<f64>() * f64::from(scale))
                        .map(|x| sight.cap.map_or(x, |c| f64::from(c) * (x / f64::from(c)).tanh()))
                        .collect();
                    let mx = sc.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let w: Vec<f64> = sc.iter().map(|x| (x - mx).exp()).collect();
                    let den: f64 = w.iter().sum();
                    for d in 0..hd {
                        out[((bi * nh + h) * t + i) * hd + d] = w.iter().enumerate().map(|(j, wj)| wj * f64::from(v[(kh * kv + from + j) * hd + d])).sum::<f64>() / den;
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
        let band = |window, cap| Sight { causal: true, window, cap };
        for &(b, nh, nkv, t, kv, hd, sight) in &[
            (1, 4, 1, 70, 90, 256, band(Some(21), None)),
            (1, 4, 1, 200, 327, 64, band(Some(128), None)),
            (1, 4, 2, 3, 700, 256, band(Some(500), None)),
            (1, 4, 2, 9, 9, 32, band(Some(1), None)),
            (1, 8, 4, 40, 95, 128, band(Some(56), Some(3.0))),
            (2, 8, 4, 1, 140, 64, Sight { cap: Some(2.0), ..Sight::ALL }),
            (1, 4, 2, 70, 70, 64, Sight::CAUSAL),
            (1, 6, 1, 37, 101, 128, Sight::CAUSAL),
            (1, 2, 2, 9, 9, 96, Sight::CAUSAL),
            (1, 4, 2, 33, 200, 32, Sight::CAUSAL),
            (2, 2, 1, 1, 130, 16, Sight::ALL),
            (1, 12, 2, 1, 700, 128, Sight::CAUSAL),
            (1, 4, 4, 9, 90, 40, Sight::CAUSAL),
            (1, 6, 3, 5, 5, 8, Sight::ALL),
            (1, 12, 2, 2, 1503, 128, Sight::CAUSAL),
            (1, 16, 16, 1, 1000, 128, Sight::CAUSAL),
            (2, 6, 2, 3, 900, 40, Sight::CAUSAL),
        ] {
            let q = data(b * nh * t * hd, 1);
            let k = data(b * nkv * kv * hd, 2);
            let v = data(b * nkv * kv * hd, 3);
            let scale = 1.0 / (hd as f32).sqrt();
            let run = || attend_host(&q, (&k, kv), (&v, kv), [b, nh, t, hd], [nkv, kv], scale, sight);
            let got = run();
            // However it is cut into tasks.
            for _ in 0..4 {
                let err = run().iter().zip(&got).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                assert!(err < 1e-5, "another cut: {err}");
            }
            let want = reference(&q, &k, &v, [b, nh, t, hd], [nkv, kv], scale, sight);
            let err = got.iter().zip(&want).map(|(&g, &w)| (f64::from(g) - w).abs()).fold(0f64, f64::max);
            assert!(err < 2e-5, "shape {:?}: max err {err}", (b, nh, nkv, t, kv, hd, sight));
            // An f16 cache gives what its values in f32 give.
            let half = |x: &[f32]| x.iter().map(|&x| burn::tensor::f16::from_f32(x)).collect::<Vec<_>>();
            let back = |x: &[burn::tensor::f16]| x.iter().map(|x| x.to_f32()).collect::<Vec<_>>();
            let (kh, vh) = (half(&k), half(&v));
            let (kb, vb) = (back(&kh), back(&vh));
            let got = attend_host(&q, (&kh, kv), (&vh, kv), [b, nh, t, hd], [nkv, kv], scale, sight);
            let want = attend_host(&q, (&kb, kv), (&vb, kv), [b, nh, t, hd], [nkv, kv], scale, sight);
            assert_eq!(got, want, "f16, shape {:?}", (b, nh, nkv, t, kv, hd, sight));
            // An e4m3 cache gives what its codes' values in f32 give.
            let codes = |x: &[f32]| x.iter().map(|&x| super::cell::e4m3_encode(x)).collect::<Vec<_>>();
            let back8 = |x: &[u8]| x.iter().map(|&x| super::cell::e4m3_decode(x)).collect::<Vec<_>>();
            let (kc, vc) = (codes(&k), codes(&v));
            let (kb, vb) = (back8(&kc), back8(&vc));
            let got = attend_host(&q, (&kc, kv), (&vc, kv), [b, nh, t, hd], [nkv, kv], scale, sight);
            let want = attend_host(&q, (&kb, kv), (&vb, kv), [b, nh, t, hd], [nkv, kv], scale, sight);
            assert_eq!(got, want, "e4m3, shape {:?}", (b, nh, nkv, t, kv, hd, sight));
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
            let run = || attend_host(&q, (&k, kv), (&v, kv), [1, nh, 1, hd], [nkv, kv], 0.125, Sight::CAUSAL);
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
            let out = |c: &Tensor<4>| flat(&attention(q.clone(), c.clone(), c.clone(), 0.5, Sight::CAUSAL));
            assert_eq!(out(&got), out(&want));
        }
    }

    /// Rough, one thread: the kernel alone, from the first-level cache to
    /// memory.
    #[test]
    #[ignore = "benchmark"]
    fn keys_alone() {
        let hd = 128;
        for kv in [32usize, 512, 8192, 131_072] {
            let (k, v) = (data(kv * hd, 1), data(kv * hd, 2));
            let half = |x: &[f32]| x.iter().map(|&x| burn::tensor::f16::from_f32(x)).collect::<Vec<_>>();
            let (kh, vh) = (half(&k), half(&v));
            for rows in [1, 6] {
                let q = data(rows * hd, 3);
                let mut o = vec![0f32; rows * (2 + hd)];
                let p = Span { t: 1, hd, j0: 0, kv, scale: 0.09, sight: Sight::ALL };
                let mut best = [f64::MAX; 2];
                for _ in 0..12 {
                    for (arm, best) in best.iter_mut().enumerate() {
                        let n = (1 << 18) / kv / rows + 1;
                        let t = std::time::Instant::now();
                        for _ in 0..n {
                            if arm == 0 { keys(&q, &k, &v, &mut o, p) } else { keys(&q, &kh, &vh, &mut o, p) }
                            std::hint::black_box(&mut o);
                        }
                        *best = best.min(t.elapsed().as_secs_f64() * 1e9 / (n * kv) as f64);
                    }
                }
                println!("keys alone: {kv} keys, {rows} rows: f32 {:.1} ns a key, f16 {:.1}", best[0], best[1]);
            }
        }
    }

    /// Rough, in process: a decode step's attention over 16 layers of cache
    /// in f32 and in f16, taking turns; and a prompt's last piece.
    #[test]
    #[ignore = "benchmark"]
    fn direct_hot() {
        let half = |x: &[f32]| x.iter().map(|&x| burn::tensor::f16::from_f32(x)).collect::<Vec<_>>();
        for (nh, nkv, hd) in [(12, 2, 128), (16, 16, 128)] {
            for kv in [128usize, 512, 1024, 2048, 4096] {
                let layers: Vec<_> = (0..16).map(|l| (data(nkv * kv * hd, l + 2), data(nkv * kv * hd, l + 50))).collect();
                let halves: Vec<_> = layers.iter().map(|(k, v)| (half(k), half(v))).collect();
                for t in [1, 256.min(kv)] {
                    let q = data(nh * hd * t, 1);
                    let mut ms = [Vec::new(), Vec::new()];
                    for i in 0..if t == 1 { 80 } else { 6 } {
                        for (arm, ms) in ms.iter_mut().enumerate() {
                            crate::flex::team::scoped(|| {
                                let at = std::time::Instant::now();
                                for l in 0..layers.len() {
                                    let dims = ([1, nh, t, hd], [nkv, kv]);
                                    std::hint::black_box(if arm == 0 {
                                        attend_host(&q, (&layers[l].0, kv), (&layers[l].1, kv), dims.0, dims.1, 0.09, Sight::CAUSAL)
                                    } else {
                                        attend_host(&q, (&halves[l].0, kv), (&halves[l].1, kv), dims.0, dims.1, 0.09, Sight::CAUSAL)
                                    });
                                }
                                if t > 1 || i >= 30 {
                                    ms.push(at.elapsed().as_secs_f64() * 1e3);
                                }
                            });
                        }
                    }
                    ms.iter_mut().for_each(|m| m.sort_by(f64::total_cmp));
                    let at = |m: &Vec<f64>| (m[m.len() / 10], m[m.len() / 2]);
                    println!("{nh}/{nkv} heads, {kv} keys, {t} rows: f32 p10, median {:.2?} ms, f16 {:.2?} ms", at(&ms[0]), at(&ms[1]));
                }
            }
        }
    }
}
