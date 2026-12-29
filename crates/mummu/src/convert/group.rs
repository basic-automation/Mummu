//! Experts as paths through the whole model. Expert `e` of every layer is one
//! path: its neurons fire on the same tokens (first grouping), and then
//! the splines decide: a neuron goes to the path its curves run through, in
//! any layer, both ways (its helpers and those it helps).

use burn::tensor::{Device, Tensor};
use rayon::prelude::*;

use super::trace::Traced;
use super::util::{Rng, host, pad16, tensor};

/// `group[layer][neuron]`: an expert, or `ALWAYS` for the part every token runs.
pub const ALWAYS: i32 = -1;

/// Each row (neuron) to one column (path), every column taking `cap`, the best scores first.
pub(crate) fn balanced(score: &[f32], e: usize, cap: usize) -> Vec<i32> {
    let n = score.len() / e;
    let mut order: Vec<usize> = (0..score.len()).collect();
    order.par_sort_unstable_by(|&a, &b| score[b].total_cmp(&score[a]));
    let (mut got, mut room) = (vec![-1i32; n], vec![cap; e]);
    for f in order {
        let (i, j) = (f / e, f % e);
        if got[i] < 0 && room[j] > 0 {
            got[i] = j as i32;
            room[j] -= 1;
        }
    }
    got
}

/// What each neuron gives on each fitted token (firing times its output
/// weights' length), each row of length one, kept on the host: the steps take
/// the rows they read to the card in pieces under [`MAX_BUF`] (cubecl takes at
/// most a quarter of the card in one buffer, and neurons x tokens grows past it).
pub struct Prof {
    v: Vec<f32>,
    tok: usize,
    device: Device,
}

/// At most this many f32 values in one buffer on the card (1 GB).
const MAX_BUF: usize = 1 << 28;

/// The profile, and each neuron's strength.
fn profile(t: &Traced, device: &Device) -> (Prof, Vec<f32>) {
    let tok = t.fit_tokens;
    let mut give = t.fit.clone();
    give.par_chunks_mut(tok).zip(&t.down).for_each(|(r, d)| r.iter_mut().for_each(|v| *v = v.abs() * d));
    // Strength: mean square (favours neurons that fire hard on a few tokens).
    // CORE_BY=l1: mean size instead (favours neurons that fire on most
    // tokens, which no router can leave out).
    let l1 = std::env::var("CORE_BY").is_ok_and(|v| v == "l1");
    let strength: Vec<f32> = give.par_chunks(tok).map(|r| if l1 { r.iter().map(|v| v.abs()).sum::<f32>() / tok as f32 } else { r.iter().map(|v| v * v).sum::<f32>() / tok as f32 }).collect();
    give.par_chunks_mut(tok).for_each(|r| {
        let l = r.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
        r.iter_mut().for_each(|v| *v /= l);
    });
    (Prof { v: give, tok, device: device.clone() }, strength)
}

/// Unit-length centres of each path's profiles: `[e, tokens]` (tokens padded to 16), on the card.
fn centres(prof: &Prof, flat: &[i32], e: usize) -> Tensor<2> {
    let tok = prof.tok;
    let (sum, count) = prof
        .v
        .par_chunks(tok)
        .zip(flat.par_iter())
        .fold(|| (vec![0.0f64; e * tok], vec![0.0f64; e]), |(mut s, mut c), (r, &g)| {
            if g >= 0 {
                let g = g as usize;
                s[g * tok..(g + 1) * tok].iter_mut().zip(r).for_each(|(a, &b)| *a += f64::from(b));
                c[g] += 1.0;
            }
            (s, c)
        })
        .reduce(|| (vec![0.0f64; e * tok], vec![0.0f64; e]), |(mut s, mut c), (s2, c2)| {
            s.iter_mut().zip(s2).for_each(|(a, b)| *a += b);
            c.iter_mut().zip(c2).for_each(|(a, b)| *a += b);
            (s, c)
        });
    let pt = pad16(tok);
    let mut out = vec![0.0f32; e * pt];
    for g in 0..e {
        let row = &sum[g * tok..(g + 1) * tok];
        let mean: Vec<f64> = row.iter().map(|v| v / count[g].max(1.0)).collect();
        let len = mean.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-12);
        out[g * pt..g * pt + tok].iter_mut().zip(&mean).for_each(|(o, v)| *o = (v / len) as f32);
    }
    tensor(out, [e, pt], &prof.device)
}

/// Scores of the free neurons of layer `l` against the centres: `[rows, e]`.
fn against(prof: &Prof, off: usize, rows: &[usize], cent: &Tensor<2>) -> Vec<f32> {
    let (tok, pt) = (prof.tok, pad16(prof.tok));
    let per = (MAX_BUF / pt).max(16) / 16 * 16;
    let mut out = Vec::with_capacity(rows.len() * cent.dims()[0]);
    for part in rows.chunks(per) {
        let np = pad16(part.len());
        let mut v = vec![0.0f32; np * pt];
        v.par_chunks_mut(pt).zip(part.par_iter()).for_each(|(o, &r)| o[..tok].copy_from_slice(&prof.v[(off + r) * tok..(off + r + 1) * tok]));
        let s = host(tensor(v, [np, pt], &prof.device).matmul(cent.clone().transpose()));
        out.extend_from_slice(&s[..part.len() * cent.dims()[0]]);
    }
    out
}

/// The first grouping: `core` neurons of each layer run for every token,
/// first those that fire far harder on a text's first token (`first_giant`:
/// left to a router, a passage's first state breaks whenever their expert is
/// not picked, and every later token with it), then the strongest; the rest
/// go to `e` paths of equal width whose neurons fire on the same tokens in
/// every layer.
#[must_use]
pub fn by_firing(t: &Traced, first_giant: &[bool], e: usize, core: usize, seed: u64, device: &Device) -> (Vec<Vec<i32>>, Prof) {
    let l_n = t.layers;
    // Each layer's always-on part in proportion to its width (`core` of the
    // widest), grown until the rest splits into `e` equal experts; a layer
    // too narrow for `e` experts of two neurons runs whole for every token.
    let cores: Vec<usize> = t.units.iter().map(|&n| {
        if n < 2 * e {
            return n;
        }
        let mut c = (core * n).div_ceil(t.inter.max(1));
        while (n - c) % e != 0 {
            c += 1;
        }
        c
    }).collect();
    let caps: Vec<usize> = t.units.iter().zip(&cores).map(|(&n, &c)| (n - c) / e).collect();
    let (prof, strength) = profile(t, device);
    let mut rng = Rng::new(seed);
    let mut g: Vec<Vec<i32>> = t.units.iter().map(|&n| vec![-2i32; n]).collect();
    for l in 0..l_n {
        let (n, o, core) = (t.units[l], t.off(l), cores[l]);
        let mut by: Vec<usize> = (0..n).collect();
        let key = |i: usize| (first_giant[o + i], strength[o + i]);
        by.sort_by(|&a, &b| key(b).0.cmp(&key(a).0).then(key(b).1.total_cmp(&key(a).1)));
        // More giants than the always-on part holds: the strongest of them stay (sorted first).
        for &i in &by[..core] {
            g[l][i] = ALWAYS;
        }
        let free: Vec<usize> = (0..n).filter(|&i| g[l][i] == -2).collect();
        for (j, &k) in rng.order(free.len()).iter().enumerate() {
            g[l][free[k]] = (j % e) as i32;
        }
    }
    for turn in 0..12 {
        let flat: Vec<i32> = g.iter().flatten().copied().collect();
        let cent = centres(&prof, &flat, e);
        let mut moved = 0;
        for l in 0..l_n {
            let rows: Vec<usize> = (0..t.units[l]).filter(|&i| g[l][i] >= 0).collect();
            if rows.is_empty() {
                continue;
            }
            let new = balanced(&against(&prof, t.off(l), &rows, &cent), e, caps[l]);
            for (&r, &v) in rows.iter().zip(&new) {
                moved += usize::from(g[l][r] != v);
                g[l][r] = v;
            }
        }
        eprintln!("grouping by firing, turn {turn}: {moved} moved");
        if (moved as f64) < 0.002 * t.total() as f64 {
            break;
        }
    }
    (g, prof)
}

/// Experts as paths traced by the splines (`near`, `shares` per neuron),
/// starting from `g`; `prof` is [`by_firing`]'s profile.
#[must_use]
pub fn by_splines(mut g: Vec<Vec<i32>>, prof: &Prof, near: &[Vec<usize>], shares: &[Vec<f32>], e: usize) -> Vec<Vec<i32>> {
    let l_n = g.len();
    let offs: Vec<usize> = g.iter().scan(0, |a, r| { let o = *a; *a += r.len(); Some(o) }).collect();
    let total: usize = g.iter().map(Vec::len).sum();
    let caps: Vec<usize> = g.iter().map(|r| r.iter().filter(|&&v| v == 0).count()).collect();
    let w: Vec<Vec<f32>> = shares
        .iter()
        .map(|s| {
            let sum: f32 = s.iter().map(|v| v.abs()).sum::<f32>().max(1e-12);
            s.iter().map(|v| v.abs() / sum).collect()
        })
        .collect();
    for turn in 0..30 {
        let flat: Vec<i32> = g.iter().flatten().copied().collect();
        let mut s = vec![0.0f32; total * e];
        let (mut inside, mut all) = (0.0f64, 0.0f64);
        for i in 0..total {
            for (&j, &wj) in near[i].iter().zip(&w[i]) {
                if wj == 0.0 {
                    continue;
                }
                if flat[j] >= 0 {
                    s[i * e + flat[j] as usize] += wj; // through its helpers
                    all += f64::from(wj);
                    if flat[j] == flat[i] {
                        inside += f64::from(wj);
                    }
                }
                if flat[i] >= 0 {
                    s[j * e + flat[i] as usize] += wj; // through those it helps
                }
            }
        }
        let cent = centres(prof, &flat, e);
        let mut moved = 0;
        for l in 0..l_n {
            let rows: Vec<usize> = (0..g[l].len()).filter(|&i| g[l][i] >= 0).collect();
            if rows.is_empty() {
                continue;
            }
            let o = offs[l];
            let firing = against(prof, o, &rows, &cent);
            let score: Vec<f32> = rows.iter().enumerate().flat_map(|(r, &i)| (0..e).map(move |c| (r, i, c))).map(|(r, i, c)| s[(o + i) * e + c] + 0.1 * firing[r * e + c]).collect();
            let new = balanced(&score, e, caps[l]);
            for (&r, &v) in rows.iter().zip(&new) {
                moved += usize::from(g[l][r] != v);
                g[l][r] = v;
            }
        }
        eprintln!("grouping by splines, turn {turn}: {moved} moved; curve weight inside its own path {:.1}%", 100.0 * inside / all.max(1e-12));
        if (moved as f64) < 0.002 * total as f64 {
            break;
        }
    }
    g
}
