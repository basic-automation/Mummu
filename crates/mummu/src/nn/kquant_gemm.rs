//! Prefill GEMM on the k-quant blocks: weight panels repacked into an
//! interleaved integer layout, activations in the same `Q8_K` blocks the
//! row kernels use.
//!
//! The row kernels ([`super::rows_avx512`] and friends) unpack each weight
//! block once and dot it against every activation row, keeping one float
//! accumulator per row in memory: every output row re-streams the whole
//! activation matrix from L2 and pays a load and a store per row per block.
//! Here (llama.cpp's `q4_Kx8` repack idea, generalised to every k-quant
//! this module runs): a task takes a panel of [`NR`] output rows, unpacks
//! their blocks once into `u8` values interleaved four inputs at a time
//! (`[k/4][NR][4]`, one 64-byte vector per 16 outputs), and multiplies it
//! by [`MR`] activation rows at a time with every accumulator in registers:
//! per four inputs, two weight loads, `MR` four-byte broadcasts and
//! `2·MR` `u8 × i8` dots (`vpdpbusd` / `sdot`).
//!
//! The integer sums are the same exact sums the row kernels form (the
//! sub-block scale is applied per sub-block in integers; the `Q4_K` /
//! `Q5_K` mins and the `Q6_K` offset of 32 through the activation block
//! sums), so the result differs from them only in the per-block float
//! accumulation order. The panel lives for one task (no resident copy: the
//! model's bytes stay the file's blocks).

use super::{KQuantWeight, Kind, QK, unpack, Unpacked};

/// Output rows per panel (two 16-lane vectors).
pub(super) const NR: usize = 32;
/// Activation rows per micro-tile.
const MR: usize = 4;

/// Sub-blocks per block and their length.
const fn subs(kind: Kind) -> usize {
    if matches!(kind, Kind::Q6K) { 16 } else { 8 }
}

/// Does the GEMM cover `kind`?
pub(super) const fn covers(kind: Kind) -> bool {
    matches!(kind, Kind::Q4K | Kind::Q5K | Kind::Q6K)
}

/// One panel: `NR` output rows from `o0`, unpacked.
pub(super) struct Panel {
    /// `[nb][64 k4][NR][4]` unsigned values (`Q6_K`: `q + 32`).
    q: Vec<u8>,
    /// `[nb][subs][NR]` sub-block scales.
    sc: Vec<i32>,
    /// `[nb][subs/2][NR][2]` pairs: `Q4_K`/`Q5_K` mins, `Q6_K` scales.
    pair: Vec<i16>,
    /// `[nb][NR]` block scale and min scale.
    d: Vec<f32>,
    dmin: Vec<f32>,
}

impl Panel {
    fn new(nb: usize, ns: usize) -> Self {
        let mut p = Self { q: Vec::new(), sc: Vec::new(), pair: Vec::new(), d: Vec::new(), dmin: Vec::new() };
        p.reshape(nb, ns);
        p
    }

    /// Sizes the buffers for `nb` blocks of `ns` sub-blocks, keeping their
    /// allocations; [`Self::fill`] overwrites what the kernels read.
    fn reshape(&mut self, nb: usize, ns: usize) {
        self.q.resize(nb * QK * NR, 0);
        self.sc.resize(nb * ns * NR, 0);
        self.pair.resize(nb * ns * NR, 0);
        self.d.resize(nb * NR, 0.0);
        self.dmin.resize(nb * NR, 0.0);
    }

    fn fill(&mut self, w: &KQuantWeight, o0: usize) {
        fill_panel(self, w, o0);
    }
}

crate::flex::elementwise::simd! {
    /// Unpacks the `NR` output rows from `o0` of `w` into `panel`.
    fn fill_panel(panel: &mut Panel, w: &KQuantWeight, o0: usize) {
        let (nb, ns) = (w.inp / QK, subs(w.kind));
        let (rb, bb) = (w.row_bytes(), w.kind.block_bytes());
        let q6 = w.kind == Kind::Q6K;
        let mut u = Unpacked { q: [0; QK], sc: [0; 16], mn: [0; 8], d: 0.0, dmin: 0.0 };
        for o in 0..NR {
            if o0 + o >= w.out {
                // Padding rows: zero weights and scales.
                for b in 0..nb {
                    for t in 0..QK / 4 {
                        panel.q[((b * (QK / 4) + t) * NR + o) * 4..][..4].fill(0);
                    }
                    for s in 0..ns {
                        panel.sc[(b * ns + s) * NR + o] = 0;
                    }
                    for p in 0..ns / 2 {
                        panel.pair[((b * ns / 2 + p) * NR + o) * 2..][..2].fill(0);
                    }
                    panel.d[b * NR + o] = 0.0;
                    panel.dmin[b * NR + o] = 0.0;
                }
                continue;
            }
            let row = &w.bytes[(o0 + o) * rb..(o0 + o + 1) * rb];
            for b in 0..nb {
                unpack(w.kind, &row[b * bb..(b + 1) * bb], &mut u);
                let add = if q6 { 32 } else { 0 };
                let mut v = [0u8; QK];
                for (d, q) in v.iter_mut().zip(&u.q) {
                    *d = q.wrapping_add(add) as u8;
                }
                let base = b * (QK / 4) * NR * 4 + o * 4;
                for (t, c) in v.chunks_exact(4).enumerate() {
                    panel.q[base + t * NR * 4..][..4].copy_from_slice(c);
                }
                for s in 0..ns {
                    panel.sc[(b * ns + s) * NR + o] = u.sc[s];
                }
                for p in 0..ns / 2 {
                    let (x, y) = if q6 { (u.sc[2 * p], u.sc[2 * p + 1]) } else { (u.mn[2 * p], u.mn[2 * p + 1]) };
                    let dst = &mut panel.pair[((b * ns / 2 + p) * NR + o) * 2..][..2];
                    dst[0] = x as i16;
                    dst[1] = y as i16;
                }
                panel.d[b * NR + o] = u.d;
                panel.dmin[b * NR + o] = u.dmin;
            }
        }
    }
}

/// Activation rows quantized to the row kernels' `Q8_K` blocks (the same
/// values), laid out block-major: a tile reads the same block of
/// consecutive rows, so they sit next to each other instead of a whole row
/// apart (a page each on wide inputs).
#[derive(Default)]
pub(super) struct BlockActs {
    m: usize,
    /// Blocks per row.
    nb: usize,
    /// `[nb][m][256]`.
    qs: Vec<i8>,
    /// `[nb][m]`.
    d: Vec<f32>,
    /// `[nb][m][subs/2]`: block sums as `i16` pairs packed in an `i32`.
    /// `Q4_K`/`Q5_K` the four (32-sum, 32-sum) pairs of the eight
    /// sub-blocks; `Q6_K` the eight (16-sum, 16-sum) pairs.
    pairs: Vec<i32>,
}

impl BlockActs {
    /// Values, block sums and scales, laid out as their fields say.
    pub(super) fn parts(&self) -> (&[i8], &[i32], &[f32]) {
        (&self.qs, &self.pairs, &self.d)
    }

    /// Quantizes `x [m, inp]` for `kind` into this value's buffers (grown,
    /// never shrunk).
    fn fill(&mut self, kind: Kind, x: &[f32], m: usize, inp: usize) {
        use rayon::prelude::*;
        /// (block, row) pairs per task.
        const TASK: usize = 32;
        let (nb, np) = (inp / QK, subs(kind) / 2);
        (self.m, self.nb) = (m, nb);
        self.qs.resize(m * nb * QK, 0);
        self.d.resize(m * nb, 0.0);
        self.pairs.resize(m * nb * np, 0);
        self.qs
            .par_chunks_mut(TASK * QK)
            .zip(self.d.par_chunks_mut(TASK))
            .zip(self.pairs.par_chunks_mut(TASK * np))
            .enumerate()
            .for_each(|(t, ((qs, d), pairs))| {
                for (i, ((q, d), pairs)) in qs.chunks_exact_mut(QK).zip(d).zip(pairs.chunks_exact_mut(np)).enumerate() {
                    let (b, r) = ((t * TASK + i) / m, (t * TASK + i) % m);
                    let mut bs = [0i32; 16];
                    // The quantizer leaves an all-zero block untouched.
                    q.fill(0);
                    *d = 0.0;
                    super::quantize_acts(kind, &x[r * inp + b * QK..][..QK], q, std::slice::from_mut(d), &mut bs);
                    for (p, v) in pairs.iter_mut().enumerate() {
                        let (x, y) = if kind == Kind::Q6K {
                            (bs[2 * p], bs[2 * p + 1])
                        } else {
                            (bs[4 * p] + bs[4 * p + 1], bs[4 * p + 2] + bs[4 * p + 3])
                        };
                        *v = i32::from(x as i16 as u16) | (i32::from(y as i16) << 16);
                    }
                }
            });
    }
}

/// `x[m, in] · Wᵀ` as `[m, out]` through panels; `None` when this CPU or
/// `kind` has no GEMM kernel. `there`: how many of the last rows of `w` the
/// GPU that holds them computes meanwhile.
pub(super) fn gemm(w: &KQuantWeight, x: &[f32], m: usize, there: Option<(&super::shared::Held, usize)>) -> Option<Vec<f32>> {
    /// Rows whose activation buffers are worth keeping: the largest
    /// micro-batch a prompt is walked in. A longer all-rows forward gives
    /// its buffers back instead of leaving them resident.
    const KEEP_ROWS: usize = 1024;
    // One prompt's activations at a time; a second caller brings its own.
    static ACTS: std::sync::Mutex<BlockActs> =
        std::sync::Mutex::new(BlockActs { m: 0, nb: 0, qs: Vec::new(), d: Vec::new(), pairs: Vec::new() });
    let k = kernel()?;
    if !covers(w.kind) {
        return None;
    }
    let mut own = BlockActs::default();
    let mut held = ACTS.try_lock().ok();
    let a = held.as_deref_mut().unwrap_or(&mut own);
    a.fill(w.kind, x, m, w.inp);
    let mut y: Vec<f32> = Vec::with_capacity(m * w.out);
    let yp = y.as_mut_ptr() as usize;
    let sent = there.and_then(|(h, rows)| h.start(a, m, rows));
    let here = w.out - sent.as_ref().map_or(0, |s| s.rows);
    gemm_acts(k, w, a, m, 0..here, yp);
    let put = |r: usize, row: &[u8]| {
        for (o, v) in row.chunks_exact(4).enumerate() {
            // SAFETY: row `r < m`, column `here + o < out`; no other task
            // writes either.
            unsafe { (yp as *mut f32).add(r * w.out + here + o).write(f32::from_le_bytes([v[0], v[1], v[2], v[3]])) };
        }
    };
    if sent.is_some_and(|s| !s.finish(put)) {
        gemm_acts(k, w, a, m, here..w.out, yp);
    }
    // SAFETY: capacity reserved above, and all `m * out` floats written:
    // columns `0..here` by the first call, the others by `put` or the second.
    unsafe { y.set_len(m * w.out) };
    if m > KEEP_ROWS {
        *a = BlockActs::default();
    }
    Some(y)
}

/// Output rows `cols` of [`gemm`] over quantized activations, into the
/// `[m, out]` floats at `yp`: every element of those columns is written (the
/// panels cover them, the row chunks the rows).
fn gemm_acts(k: Kernel, w: &KQuantWeight, a: &BlockActs, m: usize, cols: std::ops::Range<usize>, yp: usize) {
    use rayon::prelude::*;
    let (nb, ns, out) = (a.nb, subs(w.kind), w.out);
    if cols.is_empty() {
        return;
    }
    // Enough tasks to keep every thread busy on narrow outputs: split the
    // rows too (each row chunk repacks its panel; the pack is a small
    // fraction of a chunk's dots).
    let panels = cols.len().div_ceil(NR);
    let want = 16 * rayon::current_num_threads();
    let chunks = want.div_ceil(panels).clamp(1, m.div_ceil(64).max(1));
    let rows = m.div_ceil(chunks);
    if chunks == 1 {
        // Wide outputs: one task per panel, packed in the task.
        (0..panels).into_par_iter().for_each_init(
            || Panel::new(nb, ns),
            |p, pi| {
                let o0 = cols.start + pi * NR;
                p.fill(w, o0);
                let n = NR.min(cols.end - o0);
                // SAFETY: tasks own disjoint columns of `y` `[m, out]`,
                // which outlives the loop; the kernel was chosen for this
                // CPU's features.
                unsafe { k(w.kind, a, p, (yp as *mut f32).add(o0), out, n, 0..m) };
            },
        );
        return;
    }
    // Narrow outputs: rows split too, so every panel is packed once up
    // front (in parallel, into buffers kept between calls) and shared by
    // its row chunks. One set per process, not per thread: it holds a whole
    // unpacked weight (16 MB for a wide FFN), and every worker that ever
    // called in would keep its own. Only ever `try_lock`ed: a caller that
    // finds it taken (a MoE layer's experts run as rayon tasks and re-enter
    // on a worker waiting inside another call) packs into its own instead of
    // waiting, so holding it across the parallel loops cannot deadlock.
    static SHARED: std::sync::Mutex<Vec<Panel>> = std::sync::Mutex::new(Vec::new());
    let mut own = Vec::new();
    let mut held = SHARED.try_lock().ok();
    let shared = held.as_deref_mut().unwrap_or(&mut own);
    while shared.len() < panels {
        shared.push(Panel::new(nb, ns));
    }
    shared[..panels].par_iter_mut().enumerate().for_each(|(pi, p)| {
        p.reshape(nb, ns);
        p.fill(w, cols.start + pi * NR);
    });
    let packed = &shared[..panels];
    (0..panels * chunks).into_par_iter().for_each(|t| {
        let (pi, ci) = (t / chunks, t % chunks);
        let o0 = cols.start + pi * NR;
        let r = ci * rows..((ci + 1) * rows).min(m);
        if r.is_empty() {
            return;
        }
        let n = NR.min(cols.end - o0);
        // SAFETY: tasks own disjoint (rows, columns) of `y`, as above.
        unsafe { k(w.kind, a, &packed[pi], (yp as *mut f32).add(o0), out, n, r) };
    });
}

/// Does this CPU have a GEMM kernel?
pub(super) fn available() -> bool {
    kernel().is_some()
}

type Kernel = unsafe fn(Kind, &BlockActs, &Panel, *mut f32, usize, usize, std::ops::Range<usize>);

/// The GEMM kernel this CPU runs, if any (chosen once).
fn kernel() -> Option<Kernel> {
    static PICK: std::sync::OnceLock<Option<Kernel>> = std::sync::OnceLock::new();
    *PICK.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512bw")
                && std::arch::is_x86_feature_detected!("avx512vnni")
                && std::arch::is_x86_feature_detected!("fma")
            {
                return Some(x86::vnni as Kernel);
            }
            if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
                return Some(x86::avx2 as Kernel);
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("dotprod") {
                return Some(arm::dotprod as Kernel);
            }
        }
        None
    })
}

/// The portable reference over the same panel layout (tests; and the
/// shape of every SIMD kernel below).
///
/// # Safety
/// `y` must address `[a.m, ldy]` floats with columns `[0, n)` writable.
#[allow(dead_code)]
pub(super) unsafe fn reference(kind: Kind, a: &BlockActs, p: &Panel, y: *mut f32, ldy: usize, n: usize, rows: std::ops::Range<usize>) {
    let (nb, ns) = (a.nb, subs(kind));
    let sl = QK / ns;
    let np = ns / 2;
    let q6 = kind == Kind::Q6K;
    for r in rows {
        let mut acc = [0f32; NR];
        for b in 0..nb {
            let mut iblk = [0i32; NR];
            for s in 0..ns {
                let mut isub = [0i32; NR];
                for t in s * sl / 4..(s + 1) * sl / 4 {
                    let av = &a.qs[(b * a.m + r) * QK + 4 * t..][..4];
                    let wq = &p.q[(b * (QK / 4) + t) * NR * 4..][..NR * 4];
                    for o in 0..NR {
                        for j in 0..4 {
                            isub[o] += i32::from(wq[o * 4 + j]) * i32::from(av[j]);
                        }
                    }
                }
                for o in 0..NR {
                    iblk[o] += isub[o] * p.sc[(b * ns + s) * NR + o];
                }
            }
            let mut corr = [0i32; NR];
            for pp in 0..np {
                let ap = a.pairs[(b * a.m + r) * np + pp];
                let (x, yv) = (i32::from(ap as i16), ap >> 16);
                for o in 0..NR {
                    let pr = &p.pair[((b * np + pp) * NR + o) * 2..];
                    corr[o] += i32::from(pr[0]) * x + i32::from(pr[1]) * yv;
                }
            }
            let ad = a.d[b * a.m + r];
            for o in 0..NR {
                if q6 {
                    acc[o] += (iblk[o] - 32 * corr[o]) as f32 * (p.d[b * NR + o] * ad);
                } else {
                    acc[o] += iblk[o] as f32 * (p.d[b * NR + o] * ad);
                    acc[o] -= corr[o] as f32 * (p.dmin[b * NR + o] * ad);
                }
            }
        }
        for o in 0..n {
            // SAFETY: the caller's contract.
            unsafe { *y.add(r * ldy + o) = acc[o] };
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{BlockActs, Kind, MR, NR, Panel, QK, subs};
    use std::arch::x86_64::*;

    /// AVX-512 VNNI: 16 outputs per vector, `MR × 2` accumulators.
    ///
    /// # Safety
    /// AVX-512 F/BW/VNNI + FMA detected; `y` as [`super::reference`].
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni,fma")]
    pub(super) unsafe fn vnni(
        kind: Kind,
        a: &BlockActs,
        p: &Panel,
        y: *mut f32,
        ldy: usize,
        n: usize,
        rows: std::ops::Range<usize>,
    ) {
        // SAFETY: forwarded contract; the features were detected.
        unsafe {
            by_block(a, y, ldy, n, rows, |f, r, left, b| {
                match left {
                    1 => tile::<1>(kind, a, p, f, r, b),
                    2 => tile::<2>(kind, a, p, f, r, b),
                    3 => tile::<3>(kind, a, p, f, r, b),
                    _ => tile::<MR>(kind, a, p, f, r, b),
                }
                left.min(MR)
            });
        }
    }

    /// Runs `step(f, r, left, b)` over every block `b` and the activation
    /// rows `rows`: it adds block `b` of up to `left` rows from `r` to `f`
    /// `[..][NR]` and returns how many it took.
    ///
    /// Blocks outside, rows inside: one block of the panel (8 KB) stays in
    /// L1 while every row of the chunk passes over it; the float
    /// accumulators live in a `[rows][NR]` buffer (L2) between blocks.
    ///
    /// # Safety
    /// `y` as [`super::reference`].
    #[inline(always)]
    unsafe fn by_block(
        a: &BlockActs,
        y: *mut f32,
        ldy: usize,
        n: usize,
        rows: std::ops::Range<usize>,
        step: impl Fn(*mut f32, usize, usize, usize) -> usize,
    ) {
        thread_local! {
            static ACC: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        ACC.with(|acc| {
            let mut acc = acc.borrow_mut();
            let len = rows.len();
            acc.clear();
            acc.resize(len * NR, 0.0);
            let f = acc.as_mut_ptr();
            for b in 0..a.nb {
                let mut i = 0;
                while i < len {
                    // SAFETY: row `i` of `len` in the buffer.
                    i += step(unsafe { f.add(i * NR) }, rows.start + i, len - i, b);
                }
            }
            for i in 0..len {
                // SAFETY: row `rows.start + i` columns `[0, n)` of `y`.
                unsafe { std::ptr::copy_nonoverlapping(f.add(i * NR), y.add((rows.start + i) * ldy), n) };
            }
        });
    }

    /// Block `b` of rows `r0..r0 + R`, accumulated into `f` `[R][NR]`.
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni,fma")]
    unsafe fn tile<const R: usize>(kind: Kind, a: &BlockActs, p: &Panel, f: *mut f32, r0: usize, b: usize) {
        let ns = subs(kind);
        let k4 = QK / ns / 4; // k4 steps per sub-block
        let np = ns / 2;
        let q6 = kind == Kind::Q6K;
        // SAFETY (whole body): every index stays inside the panel / act
        // buffers sized by `Panel::new` and `BlockActs::fill`, and `f`.
        unsafe {
            let qs = a.qs.as_ptr();
            let pq = p.q.as_ptr();
            let mut iblk = [[_mm512_setzero_si512(); 2]; R];
            for s in 0..ns {
                let mut isub = [[_mm512_setzero_si512(); 2]; R];
                let t0 = s * k4;
                for t in t0..t0 + k4 {
                    let wp = pq.add((b * (QK / 4) + t) * NR * 4);
                    let w0 = _mm512_loadu_si512(wp.cast());
                    let w1 = _mm512_loadu_si512(wp.add(64).cast());
                    for i in 0..R {
                        let av = _mm512_set1_epi32(
                            qs.add((b * a.m + r0 + i) * QK + 4 * t).cast::<i32>().read_unaligned(),
                        );
                        isub[i][0] = _mm512_dpbusd_epi32(isub[i][0], w0, av);
                        isub[i][1] = _mm512_dpbusd_epi32(isub[i][1], w1, av);
                    }
                }
                let scp = p.sc.as_ptr().add((b * ns + s) * NR);
                let s0 = _mm512_loadu_si512(scp.cast());
                let s1 = _mm512_loadu_si512(scp.add(16).cast());
                for i in 0..R {
                    iblk[i][0] = _mm512_add_epi32(iblk[i][0], _mm512_mullo_epi32(isub[i][0], s0));
                    iblk[i][1] = _mm512_add_epi32(iblk[i][1], _mm512_mullo_epi32(isub[i][1], s1));
                }
            }
            let mut corr = [[_mm512_setzero_si512(); 2]; R];
            for pp in 0..np {
                let pr = p.pair.as_ptr().add((b * np + pp) * NR * 2);
                let m0 = _mm512_loadu_si512(pr.cast());
                let m1 = _mm512_loadu_si512(pr.add(32).cast());
                for i in 0..R {
                    let ap = _mm512_set1_epi32(a.pairs[(b * a.m + r0 + i) * np + pp]);
                    corr[i][0] = _mm512_dpwssd_epi32(corr[i][0], m0, ap);
                    corr[i][1] = _mm512_dpwssd_epi32(corr[i][1], m1, ap);
                }
            }
            let dp = p.d.as_ptr().add(b * NR);
            let d0 = _mm512_loadu_ps(dp);
            let d1 = _mm512_loadu_ps(dp.add(16));
            let mp = p.dmin.as_ptr().add(b * NR);
            let n0 = _mm512_loadu_ps(mp);
            let n1 = _mm512_loadu_ps(mp.add(16));
            for i in 0..R {
                let fp = f.add(i * NR);
                let mut a0 = _mm512_loadu_ps(fp);
                let mut a1 = _mm512_loadu_ps(fp.add(16));
                let ad = _mm512_set1_ps(a.d[b * a.m + r0 + i]);
                if q6 {
                    let v0 = _mm512_sub_epi32(iblk[i][0], _mm512_slli_epi32::<5>(corr[i][0]));
                    let v1 = _mm512_sub_epi32(iblk[i][1], _mm512_slli_epi32::<5>(corr[i][1]));
                    a0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(v0), _mm512_mul_ps(d0, ad), a0);
                    a1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(v1), _mm512_mul_ps(d1, ad), a1);
                } else {
                    a0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(iblk[i][0]), _mm512_mul_ps(d0, ad), a0);
                    a1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(iblk[i][1]), _mm512_mul_ps(d1, ad), a1);
                    a0 = _mm512_fnmadd_ps(_mm512_cvtepi32_ps(corr[i][0]), _mm512_mul_ps(n0, ad), a0);
                    a1 = _mm512_fnmadd_ps(_mm512_cvtepi32_ps(corr[i][1]), _mm512_mul_ps(n1, ad), a1);
                }
                _mm512_storeu_ps(fp, a0);
                _mm512_storeu_ps(fp.add(16), a1);
            }
        }
    }

    /// AVX2 (no VNNI): 8 outputs per vector, tiles of 6 rows by half a
    /// panel (12 accumulators, 2 weights, 1 broadcast: 15 of 16 registers).
    ///
    /// `vpmaddubsw` gives `i16` pair sums, and they stay `i16` for as many
    /// steps as cannot overflow: a pair is at most `2 * 128 * wmax`, so 8
    /// steps of `Q4_K` (30720), 4 of `Q5_K` (31744), 2 of `Q6_K` (32256).
    /// `vpmaddwd` by the sub-block scale then widens and scales at once.
    ///
    /// # Safety
    /// AVX2 + FMA detected; `y` as [`super::reference`].
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn avx2(kind: Kind, a: &BlockActs, p: &Panel, y: *mut f32, ldy: usize, n: usize, rows: std::ops::Range<usize>) {
        // SAFETY: forwarded contract.
        unsafe {
            match kind {
                Kind::Q4K => avx2_steps::<8>(kind, a, p, y, ldy, n, rows),
                Kind::Q5K => avx2_steps::<4>(kind, a, p, y, ldy, n, rows),
                _ => avx2_steps::<2>(kind, a, p, y, ldy, n, rows),
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn avx2_steps<const S: usize>(kind: Kind, a: &BlockActs, p: &Panel, y: *mut f32, ldy: usize, n: usize, rows: std::ops::Range<usize>) {
        // SAFETY: forwarded contract.
        unsafe {
            by_block(a, y, ldy, n, rows, |f, r, left, b| match left {
                1 => {
                    half_tiles::<1, S>(kind, a, p, f, r, b);
                    1
                }
                2 | 3 => {
                    half_tiles::<2, S>(kind, a, p, f, r, b);
                    2
                }
                4 | 5 => {
                    half_tiles::<4, S>(kind, a, p, f, r, b);
                    4
                }
                _ => {
                    half_tiles::<6, S>(kind, a, p, f, r, b);
                    6
                }
            });
        }
    }

    /// Block `b` of rows `r0..r0 + R`, accumulated into `f` `[R][NR]`, half
    /// a panel at a time; `S` four-input steps per `i16` sum.
    #[target_feature(enable = "avx2,fma")]
    unsafe fn half_tiles<const R: usize, const S: usize>(kind: Kind, a: &BlockActs, p: &Panel, f: *mut f32, r0: usize, b: usize) {
        /// Vectors per tile.
        const V: usize = 2;
        let ns = subs(kind);
        let np = ns / 2;
        let q6 = kind == Kind::Q6K;
        // SAFETY (whole body): as `tile`.
        unsafe {
            let act: [*const i8; R] = std::array::from_fn(|i| a.qs.as_ptr().add((b * a.m + r0 + i) * QK));
            for v0 in (0..NR / 8).step_by(V) {
                let pq = p.q.as_ptr().add(b * QK * NR + 32 * v0);
                let mut iblk = [[_mm256_setzero_si256(); V]; R];
                let mut t = 0;
                for s in 0..ns {
                    // The scale in both halves of each lane.
                    let sc: [__m256i; V] = std::array::from_fn(|v| {
                        let x = _mm256_loadu_si256(p.sc.as_ptr().add((b * ns + s) * NR + 8 * (v0 + v)).cast());
                        _mm256_blend_epi16::<0xAA>(x, _mm256_slli_epi32::<16>(x))
                    });
                    for _ in 0..QK / ns / 4 / S {
                        let mut sum = [[_mm256_setzero_si256(); V]; R];
                        for _ in 0..S {
                            let w: [__m256i; V] = std::array::from_fn(|v| _mm256_loadu_si256(pq.add(t * NR * 4 + 32 * v).cast()));
                            for i in 0..R {
                                let av = _mm256_set1_epi32(act[i].add(4 * t).cast::<i32>().read_unaligned());
                                for v in 0..V {
                                    sum[i][v] = _mm256_add_epi16(sum[i][v], _mm256_maddubs_epi16(w[v], av));
                                }
                            }
                            t += 1;
                        }
                        for i in 0..R {
                            for v in 0..V {
                                iblk[i][v] = _mm256_add_epi32(iblk[i][v], _mm256_madd_epi16(sum[i][v], sc[v]));
                            }
                        }
                    }
                }
                let mut corr = [[_mm256_setzero_si256(); V]; R];
                for pp in 0..np {
                    let pr = p.pair.as_ptr().add(((b * np + pp) * NR + 8 * v0) * 2);
                    let m: [__m256i; V] = std::array::from_fn(|v| _mm256_loadu_si256(pr.add(16 * v).cast()));
                    for i in 0..R {
                        let ap = _mm256_set1_epi32(a.pairs[(b * a.m + r0 + i) * np + pp]);
                        for v in 0..V {
                            corr[i][v] = _mm256_add_epi32(corr[i][v], _mm256_madd_epi16(m[v], ap));
                        }
                    }
                }
                for v in 0..V {
                    let at = 8 * (v0 + v);
                    let dv = _mm256_loadu_ps(p.d.as_ptr().add(b * NR + at));
                    let nv = _mm256_loadu_ps(p.dmin.as_ptr().add(b * NR + at));
                    for i in 0..R {
                        let ad = _mm256_set1_ps(a.d[b * a.m + r0 + i]);
                        let fp = f.add(i * NR + at);
                        let mut acc = _mm256_loadu_ps(fp);
                        if q6 {
                            let x = _mm256_sub_epi32(iblk[i][v], _mm256_slli_epi32::<5>(corr[i][v]));
                            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(x), _mm256_mul_ps(dv, ad), acc);
                        } else {
                            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iblk[i][v]), _mm256_mul_ps(dv, ad), acc);
                            acc = _mm256_fnmadd_ps(_mm256_cvtepi32_ps(corr[i][v]), _mm256_mul_ps(nv, ad), acc);
                        }
                        _mm256_storeu_ps(fp, acc);
                    }
                }
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod arm {
    use super::{BlockActs, Kind, NR, Panel, QK, subs};
    use std::arch::aarch64::*;

    /// NEON `sdot` (`FEAT_DotProd`): 4 outputs per vector, eight vectors per
    /// panel, two activation rows per tile. Panel values are ≤ 63, so the
    /// signed dot reads them unchanged.
    ///
    /// # Safety
    /// `dotprod` detected; `y` as [`super::reference`].
    #[target_feature(enable = "neon,dotprod")]
    pub(super) unsafe fn dotprod(kind: Kind, a: &BlockActs, p: &Panel, y: *mut f32, ldy: usize, n: usize, rows: std::ops::Range<usize>) {
        let mut r = rows.start;
        while r + 2 <= rows.end {
            // SAFETY: forwarded contract.
            unsafe { tile::<2>(kind, a, p, y, ldy, n, r) };
            r += 2;
        }
        if r < rows.end {
            // SAFETY: forwarded contract.
            unsafe { tile::<1>(kind, a, p, y, ldy, n, r) };
        }
    }

    #[target_feature(enable = "neon,dotprod")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn tile<const R: usize>(
        kind: Kind,
        a: &BlockActs,
        p: &Panel,
        y: *mut f32,
        ldy: usize,
        n: usize,
        r0: usize,
    ) {
        const V: usize = NR / 4;
        let (nb, ns) = (a.nb, subs(kind));
        let k4 = QK / ns / 4;
        let np = ns / 2;
        let q6 = kind == Kind::Q6K;
        // SAFETY (whole body): as the x86 tiles.
        unsafe {
            let qs = a.qs.as_ptr();
            let pq = p.q.as_ptr();
            let mut acc = [[vdupq_n_f32(0.0); V]; R];
            for b in 0..nb {
                let mut iblk = [[vdupq_n_s32(0); V]; R];
                for s in 0..ns {
                    let mut isub = [[vdupq_n_s32(0); V]; R];
                    let t0 = s * k4;
                    for t in t0..t0 + k4 {
                        let wp = pq.add((b * (QK / 4) + t) * NR * 4);
                        let w: [int8x16_t; V] = std::array::from_fn(|v| vld1q_s8(wp.add(16 * v).cast()));
                        for i in 0..R {
                            let av = vreinterpretq_s8_s32(vdupq_n_s32(
                                qs.add((b * a.m + r0 + i) * QK + 4 * t).cast::<i32>().read_unaligned(),
                            ));
                            for v in 0..V {
                                isub[i][v] = super::super::sdot(isub[i][v], w[v], av);
                            }
                        }
                    }
                    let scp = p.sc.as_ptr().add((b * ns + s) * NR);
                    for v in 0..V {
                        let sv = vld1q_s32(scp.add(4 * v));
                        for i in 0..R {
                            iblk[i][v] = vmlaq_s32(iblk[i][v], isub[i][v], sv);
                        }
                    }
                }
                let mut corr = [[vdupq_n_s32(0); V]; R];
                for pp in 0..np {
                    let pr = p.pair.as_ptr().add((b * np + pp) * NR * 2);
                    for v in 0..V {
                        // Lanes (2o, 2o+1) for 4 outputs: de-interleave.
                        let pv = vld2_s16(pr.add(8 * v));
                        for i in 0..R {
                            let ap = a.pairs[(b * a.m + r0 + i) * np + pp];
                            let (x, yv) = (ap as i16, (ap >> 16) as i16);
                            let c = vmlal_n_s16(corr[i][v], pv.0, x);
                            corr[i][v] = vmlal_n_s16(c, pv.1, yv);
                        }
                    }
                }
                for v in 0..V {
                    let dv = vld1q_f32(p.d.as_ptr().add(b * NR + 4 * v));
                    let nv = vld1q_f32(p.dmin.as_ptr().add(b * NR + 4 * v));
                    for i in 0..R {
                        let ad = a.d[b * a.m + r0 + i];
                        if q6 {
                            let x = vsubq_s32(iblk[i][v], vshlq_n_s32::<5>(corr[i][v]));
                            acc[i][v] = vfmaq_f32(acc[i][v], vcvtq_f32_s32(x), vmulq_n_f32(dv, ad));
                        } else {
                            acc[i][v] = vfmaq_f32(acc[i][v], vcvtq_f32_s32(iblk[i][v]), vmulq_n_f32(dv, ad));
                            acc[i][v] = vfmsq_f32(acc[i][v], vcvtq_f32_s32(corr[i][v]), vmulq_n_f32(nv, ad));
                        }
                    }
                }
            }
            for i in 0..R {
                let mut t = [0f32; NR];
                for v in 0..V {
                    vst1q_f32(t.as_mut_ptr().add(4 * v), acc[i][v]);
                }
                std::ptr::copy_nonoverlapping(t.as_ptr(), y.add((r0 + i) * ldy), n);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::Acts;
    use super::*;

    #[test]
    fn concurrent_narrow_gemms_do_not_deadlock() {
        // Narrow output, many rows: the shared-panel path. Many concurrent
        // callers on the rayon pool (a MoE layer's experts) re-enter it on
        // workers that are waiting inside another call.
        use rayon::prelude::*;
        let (out, inp, m) = (16, 512, 512);
        let w = KQuantWeight::new(Kind::Q4K, out, inp, super::super::tests::blocks(Kind::Q4K, out, inp)).expect("blocks");
        let mut s = 9u64;
        let x: Vec<f32> = (0..m * inp).map(|_| (f32::from(super::super::tests::lcg(&mut s)) - 128.0) / 64.0).collect();
        let Some(one) = gemm(&w, &x, m, None) else { return };
        let all: Vec<Vec<f32>> = (0..64).into_par_iter().map(|_| gemm(&w, &x, m, None).expect("ran above")).collect();
        assert!(all.iter().all(|y| *y == one));
    }

    /// The kept panel buffers are resized between weights of different
    /// kinds and widths; no stale value may reach a later product.
    #[test]
    fn reused_panels_match_fresh_ones() {
        let m = 512;
        let weights: Vec<_> = [(Kind::Q4K, 45, 1024), (Kind::Q6K, 16, 256), (Kind::Q5K, 30, 512)]
            .into_iter()
            .map(|(kind, out, inp)| KQuantWeight::new(kind, out, inp, super::super::tests::blocks(kind, out, inp)).expect("blocks"))
            .collect();
        let mut s = 3u64;
        let x: Vec<f32> = (0..m * 1024).map(|_| (f32::from(super::super::tests::lcg(&mut s)) - 128.0) / 64.0).collect();
        let Some(k) = kernel() else { return };
        for w in weights.iter().chain(weights.iter().rev()) {
            let x = &x[..m * w.inp];
            let mut a = BlockActs::default();
            a.fill(w.kind, x, m, w.inp);
            let mut want = vec![0f32; m * w.out];
            for o0 in (0..w.out).step_by(NR) {
                let mut p = Panel::new(a.nb, subs(w.kind));
                p.fill(w, o0);
                // SAFETY: columns [o0, o0 + n) of [m, out]; `k` is this CPU's kernel.
                unsafe { k(w.kind, &a, &p, want.as_mut_ptr().add(o0), w.out, NR.min(w.out - o0), 0..m) };
            }
            assert_eq!(gemm(w, x, m, None).expect("a kernel"), want, "{:?}", w.kind);
        }
    }

    /// Every kernel equals the portable reference over the same panels,
    /// and the reference equals the row kernel to float rounding.
    #[test]
    fn gemm_matches_row_kernel() {
        for kind in [Kind::Q4K, Kind::Q5K, Kind::Q6K] {
            let (out, inp) = (45, 512);
            let w = KQuantWeight::new(kind, out, inp, super::super::tests::blocks(kind, out, inp)).expect("blocks");
            for m in [1usize, 3, 4, 7, 9, 130] {
                let mut s = 5u64 + m as u64;
                let mut x: Vec<f32> = (0..m * inp)
                    .map(|_| (f32::from(super::super::tests::lcg(&mut s)) - 128.0) / 64.0)
                    .collect();
                x[..256].iter_mut().for_each(|v| *v = 0.0);
                let a = Acts::quantize(kind, &x, m, inp);
                let mut want = vec![0f32; m * out];
                // The panels hold what 8 bits make of the rows, the row
                // kernels' first part.
                super::super::rows_generic(&w, &a, 0, out, &mut |r, o, v| if r < m { want[r * out + o] = v });
                let scale = want.iter().fold(1f32, |acc, v| acc.max(v.abs()));
                let mut ba = BlockActs::default();
                ba.fill(kind, &x, m, inp);
                let mut refy = vec![0f32; m * out];
                let mut p = Panel::new(a.nb, subs(kind));
                for t in 0..out.div_ceil(NR) {
                    p.fill(&w, t * NR);
                    let n = NR.min(out - t * NR);
                    // SAFETY: columns [t·NR, t·NR + n) of [m, out].
                    unsafe { reference(kind, &ba, &p, refy.as_mut_ptr().add(t * NR), out, n, 0..m) };
                }
                for (g, e) in refy.iter().zip(&want) {
                    assert!((g - e).abs() <= 1e-5 * scale, "{kind:?} m={m} reference: {g} vs {e}");
                }
                #[cfg(target_arch = "x86_64")]
                if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
                    // The AVX2 tile too, whatever was picked.
                    let mut got = vec![0f32; m * out];
                    for t in 0..out.div_ceil(NR) {
                        p.fill(&w, t * NR);
                        let n = NR.min(out - t * NR);
                        // SAFETY: AVX2 + FMA detected; columns as above.
                        unsafe { x86::avx2(kind, &ba, &p, got.as_mut_ptr().add(t * NR), out, n, 0..m) };
                    }
                    for (g, e) in got.iter().zip(&want) {
                        assert!((g - e).abs() <= 1e-5 * scale, "{kind:?} m={m} avx2: {g} vs {e}");
                    }
                }
                if let Some(got) = gemm(&w, &x, m, None) {
                    for (g, e) in got.iter().zip(&want) {
                        assert!((g - e).abs() <= 1e-5 * scale, "{kind:?} m={m} kernel: {g} vs {e}");
                    }
                }
            }
        }
    }

    /// The largest sums a block can hold, every sign the same way: no
    /// kernel's narrow accumulators wrap.
    #[test]
    fn extreme_values_do_not_overflow() {
        let (m, nb) = (13, 2);
        for (kind, top, scale) in [(Kind::Q4K, 15u8, 63), (Kind::Q5K, 31, 63), (Kind::Q6K, 63, -128)] {
            let (ns, np) = (subs(kind), subs(kind) / 2);
            for act in [-128i8, 127] {
                let mut p = Panel::new(nb, ns);
                p.q.fill(top);
                p.sc.fill(scale);
                p.pair.fill(scale as i16);
                p.d.fill(1.0);
                p.dmin.fill(0.5);
                let half = (i32::from(act) * (128 / np) as i32) as i16;
                let a = BlockActs {
                    m,
                    nb,
                    qs: vec![act; m * nb * QK],
                    d: vec![1.0; m * nb],
                    pairs: vec![i32::from(half as u16) | (i32::from(half) << 16); m * nb * np],
                };
                let run = |k: Kernel| {
                    let mut y = vec![0f32; m * NR];
                    // SAFETY: all of `[m, NR]`; `k` runs on this CPU.
                    unsafe { k(kind, &a, &p, y.as_mut_ptr(), NR, NR, 0..m) };
                    y
                };
                let want = run(reference);
                assert!(want[0] != 0.0);
                let mut kernels: Vec<Kernel> = kernel().into_iter().collect();
                #[cfg(target_arch = "x86_64")]
                if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
                    kernels.push(x86::avx2);
                }
                for k in kernels {
                    for (g, e) in run(k).iter().zip(&want) {
                        assert!((g - e).abs() <= 1e-5 * e.abs(), "{kind:?} {act}: {g} vs {e}");
                    }
                }
            }
        }
    }
}
