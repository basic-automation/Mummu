//! The grouping learned by back-propagation along the splines (after the
//! curves pick a first one). Nothing is turned off here: every expert runs,
//! so the model is the same whatever the grouping; the grouping is learned
//! for the tuning that turns experts off later. Each neuron's importance on a
//! token is its firing times the gradient of the answers by that firing
//! (back-propagated through the whole model); a grouping is good when, token
//! by token, that importance sits in few experts. The curves tie a neuron to
//! the neurons it runs with, in every layer, both ways: neurons joined by a
//! curve are drawn to the same path.

use burn::tensor::{DType, Device, Tensor, activation};

use super::group::balanced;
use super::trace::Traced;
use super::util::{host, ints, pad16, tensor};

/// Shares of importance left outside the `k` largest experts, per token,
/// averaged over the `real` tokens (rows past them are zero padding).
fn outside(m: Tensor<2>, k: usize, real: usize) -> Tensor<1> {
    let e = m.dims()[1];
    let det = m.clone().no_grad();
    let kth = det.clone().topk(k, 1).min_dim(1);
    let pick = det.greater_equal(kth.repeat_dim(1, e)).float();
    let keep = if m.device().is_autodiff() { Tensor::from_inner(pick) } else { pick };
    ((keep.neg() + 1.0) * m).sum().reshape([1]) / real as f64
}

/// Shares left outside what runs when each token keeps its experts by
/// importance per neuron until `budget` neurons run (at least two experts);
/// `widths`: each expert's neurons; averaged over the `real` tokens (rows
/// past them are zero padding).
fn outside_budget(m: Tensor<2>, widths: &[f32], budget: f32, real: usize) -> Tensor<1> {
    let [rows, e] = m.dims();
    let det = host(m.clone().no_grad());
    let mut keep = vec![0.0f32; rows * e];
    for r in 0..rows {
        let mut order: Vec<usize> = (0..e).filter(|&j| widths[j] > 0.5).collect();
        order.sort_by(|&a, &b| (det[r * e + b] / widths[b]).total_cmp(&(det[r * e + a] / widths[a])));
        let mut used = 0.0;
        let mut picked = Vec::new();
        for (c, &j) in order.iter().enumerate() {
            if c > 1 && used + widths[j] > budget {
                continue;
            }
            used += widths[j];
            picked.push(j);
        }
        // Two experts that together run more than the budget are charged for
        // it: what they keep counts in proportion to the budget they fit in,
        // so no width limit is needed and a giant expert does not pay.
        let fair = (budget / used).min(1.0);
        picked.into_iter().for_each(|j| keep[r * e + j] = fair);
    }
    let k = tensor(keep, [rows, e], &m.clone().no_grad().device());
    let keep = if m.device().is_autodiff() { Tensor::from_inner(k) } else { k };
    ((keep.neg() + 1.0) * m).sum().reshape([1]) / real as f64
}

/// Importance `[tokens, routed]` of layer `l`'s routed neurons `rows`.
/// Every expert keeps at least `min` neurons: an expert short of them takes
/// the neurons that score it highest from experts above `min`.
fn fill_min(score: &[f32], hard: &mut [i32], e: usize, min: usize) {
    let mut count = vec![0usize; e];
    hard.iter().filter(|&&j| j >= 0).for_each(|&j| count[j as usize] += 1);
    for j in 0..e {
        if count[j] >= min {
            continue;
        }
        let mut cand: Vec<usize> = (0..hard.len()).filter(|&i| hard[i] >= 0 && hard[i] as usize != j).collect();
        cand.sort_by(|&a, &b| (score[b * e + j] - score[b * e + hard[b] as usize]).total_cmp(&(score[a * e + j] - score[a * e + hard[a] as usize])));
        for i in cand {
            if count[j] >= min {
                break;
            }
            let from = hard[i] as usize;
            if count[from] > min {
                count[from] -= 1;
                hard[i] = j as i32;
                count[j] += 1;
            }
        }
    }
}

/// Widths made a power of two or the sum of two (each at least `min`, by default two neurons), so
/// experts pack: each expert goes to the nearest such width, the largest
/// overshoots step down until they fit in the routed neurons, the largest
/// shortfalls step up while room is left; neurons then move by score to fill
/// each expert to its width, and the few left over join the always-on expert.
fn pow2_widths(score: &[f32], hard: &mut [i32], e: usize, min: usize) {
    let n = hard.len();
    let mut want = vec![0usize; e];
    hard.iter().filter(|&&j| j >= 0).for_each(|&j| want[j as usize] += 1);
    let mut sizes: Vec<usize> = Vec::new();
    let mut a = min.next_power_of_two();
    while a <= 2 * n.max(1) {
        sizes.push(a);
        let mut b = min.next_power_of_two();
        while b < a {
            sizes.push(a + b);
            b *= 2;
        }
        a *= 2;
    }
    sizes.sort_unstable();
    sizes.dedup();
    let at = |w: usize| sizes.partition_point(|&s| s < w);
    let near = |w: usize| -> usize {
        let i = at(w.max(sizes[0]));
        if i >= sizes.len() {
            return *sizes.last().unwrap();
        }
        if i == 0 || sizes[i] - w <= w - sizes[i - 1] { sizes[i] } else { sizes[i - 1] }
    };
    let ratio = |p: usize, w: usize| p as f64 / w.max(1) as f64;
    let mut p: Vec<usize> = want.iter().map(|&w| near(w)).collect();
    while p.iter().sum::<usize>() > n {
        let j = (0..e).filter(|&j| p[j] > sizes[0]).max_by(|&x, &y| ratio(p[x], want[x]).total_cmp(&ratio(p[y], want[y])));
        let Some(j) = j else { break };
        p[j] = sizes[at(p[j]) - 1];
    }
    loop {
        let room = n - p.iter().sum::<usize>();
        let up = |j: usize| sizes.get(at(p[j]) + 1).copied();
        let j = (0..e).filter(|&j| up(j).is_some_and(|u| u - p[j] <= room)).min_by(|&x, &y| ratio(p[x], want[x]).total_cmp(&ratio(p[y], want[y])));
        match j {
            Some(j) if p[j] < want[j] => p[j] = up(j).unwrap(),
            _ => break,
        }
    }
    // Fill: every neuron by its best score margin, experts take until full.
    let mut order: Vec<(usize, usize)> = (0..n).flat_map(|i| (0..e).map(move |j| (i, j))).collect();
    order.sort_by(|&(a, x), &(b, y)| score[b * e + y].total_cmp(&score[a * e + x]));
    let (mut got, mut room) = (vec![-2i32; n], p.clone());
    for (i, j) in order {
        if got[i] == -2 && room[j] > 0 {
            got[i] = j as i32;
            room[j] -= 1;
        }
    }
    for (h, g) in hard.iter_mut().zip(got) {
        *h = if g >= 0 { g } else { super::group::ALWAYS };
    }
}

/// Both sides padded with zeros to multiples of 16 (the card's matmuls need
/// it): `[pad16(tokens), pad16(rows)]`.
fn importance(fire: &[f32], grad: &[f32], tokens: usize, off: usize, rows: &[usize], device: &Device) -> Tensor<2> {
    let (pt, nr) = (pad16(tokens), pad16(rows.len()));
    let mut v = vec![0.0f32; pt * nr];
    for (c, &i) in rows.iter().enumerate() {
        let o = (off + i) * tokens;
        for s in 0..tokens {
            v[s * nr + c] = (fire[o + s] * grad[o + s]).abs();
        }
    }
    // Stored bf16 (f32's range: products with gradients are tiny), f32 at use: all layers stay on the card.
    tensor(v, [pt, nr], device).cast(DType::BF16)
}

/// Regroup `g` (experts of equal width `cap`, `ALWAYS` kept) by `steps` of Adam.
#[must_use]
pub fn learn(t: &Traced, g: Vec<Vec<i32>>, near: &[Vec<usize>], shares: &[Vec<f32>], e: usize, steps: usize, device: &Device) -> Vec<Vec<i32>> {
    let l_n = t.layers;
    let cap = g.iter().map(|r| r.iter().filter(|&&v| v == 0).count()).max().unwrap_or(0);
    let rows: Vec<Vec<usize>> = (0..l_n).map(|l| (0..t.units[l]).filter(|&i| g[l][i] >= 0).collect()).collect();
    let mut offset = vec![0usize; l_n + 1];
    for l in 0..l_n {
        offset[l + 1] = offset[l] + rows[l].len();
    }
    let total = offset[l_n];
    let mut pos = vec![usize::MAX; t.total()];
    for l in 0..l_n {
        let o = t.off(l);
        for (c, &i) in rows[l].iter().enumerate() {
            pos[o + i] = offset[l] + c;
        }
    }
    let fit: Vec<Tensor<2>> = (0..l_n).map(|l| importance(&t.fit, &t.gfit, t.fit_tokens, t.off(l), &rows[l], device)).collect();
    let held: Vec<Tensor<2>> = (0..l_n).map(|l| importance(&t.held, &t.gheld, t.held_tokens, t.off(l), &rows[l], device)).collect();
    // Curves between routed neurons, each neuron's shares summing to one.
    let (mut pi, mut pj, mut pw) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..t.total() {
        let sum: f32 = shares[i].iter().map(|v| v.abs()).sum::<f32>().max(1e-12);
        for (&j, &s) in near[i].iter().zip(&shares[i]) {
            if s != 0.0 && pos[i] != usize::MAX && pos[j] != usize::MAX {
                pi.push(pos[i] as i64);
                pj.push(pos[j] as i64);
                pw.push(s.abs() / sum);
            }
        }
    }
    let wsum: f32 = pw.iter().sum::<f32>().max(1e-12);
    let np = pw.len();
    let mut z0 = vec![0.0f32; total * e];
    for l in 0..l_n {
        for (c, &i) in rows[l].iter().enumerate() {
            z0[(offset[l] + c) * e + g[l][i] as usize] = 2.0;
        }
    }
    let mut z = tensor(z0, [total, e], device);
    let (mut m1, mut m2) = (z.zeros_like(), z.zeros_like());
    let env = |k: &str, d: f64| std::env::var(k).ok().map_or(d, |v| v.parse().unwrap());
    // RAGGED (default on): experts of any width up to LEARN_CAP times the
    // mean, judged by importance kept per neuron run, not per expert.
    let ragged = std::env::var("RAGGED").map_or(true, |v| v != "0");
    let (rate, lb, lc) = (env("LEARN_RATE", 0.05), env("LEARN_BALANCE", if ragged { 0.0 } else { 1.0 }), env("LEARN_CURVES", 0.1));
    // Experts of any width (LEARN_CAP, times the mean, limits them if set).
    let cap = if ragged { std::env::var("LEARN_CAP").map_or(usize::MAX / 2, |v| (cap as f64 * v.parse::<f64>().unwrap()) as usize) } else { cap };
    let min_w = std::env::var("LEARN_MIN").map_or(2, |v| v.parse().unwrap());
    let active = rows.iter().filter(|r| !r.is_empty()).count().max(1);
    let mean_w = (total / active) as f32 / e as f32;
    let ks: &[usize] = if ragged { &[4, 8] } else { &[2, 4, 8] };
    let measure = |z: &Tensor<2>, data: &[Tensor<2>], real: usize| -> f32 {
        // Hard groups, as they will be used.
        let mut s = 0.0f32;
        for l in 0..l_n {
            if rows[l].is_empty() {
                continue;
            }
            let a = z.clone().slice([offset[l]..offset[l + 1], 0..e]);
            let sc = host(a);
            let mut hard = balanced(&sc, e, cap);
            if ragged {
                fill_min(&sc, &mut hard, e, min_w);
            }
            let nr = rows[l].len();
            let onehot = tensor((0..pad16(nr) * e).map(|q| if q / e < nr && hard[q / e] == (q % e) as i32 { 1.0 } else { 0.0 }).collect(), [pad16(nr), e], device);
            let m = data[l].clone().cast(DType::F32).matmul(onehot);
            let m = m.clone() / m.sum_dim(1).clamp_min(1e-12);
            s += if ragged {
                let mut w = vec![0.0f32; e];
                hard.iter().filter(|&&j| j >= 0).for_each(|&j| w[j as usize] += 1.0);
                host(outside_budget(m, &w, 4.0 * mean_w, real))[0]
            } else {
                host(outside(m, 4, real))[0]
            } / active as f32;
        }
        s
    };
    eprintln!("learning the grouping: importance outside what runs at 4 of {e} experts' neurons on other text {:.1}% before", 100.0 * measure(&z, &held, t.held_tokens));
    let (ii, jj, ww) = (ints(pi, [np], device), ints(pj, [np], device), tensor(pw, [np, 1], device));
    let addev = device.clone().autodiff();
    for step in 1..=steps {
        let za = Tensor::<2>::from_inner(z.clone()).require_grad();
        let a = activation::softmax(za.clone(), 1);
        let mut off = Tensor::<1>::zeros([1], &addev);
        let mut bal = Tensor::<1>::zeros([1], &addev);
        for l in 0..l_n {
            if rows[l].is_empty() {
                continue;
            }
            let al = a.clone().slice([offset[l]..offset[l + 1], 0..e]);
            // Zero rows for the padded neurons (the importance is padded the same way).
            let nr = offset[l + 1] - offset[l];
            let alp = if pad16(nr) > nr { Tensor::cat(vec![al.clone(), Tensor::<2>::zeros([pad16(nr) - nr, e], &addev)], 0) } else { al.clone() };
            let m = Tensor::<2>::from_inner(fit[l].clone().cast(DType::F32)).matmul(alp);
            let m = m.clone() / m.sum_dim(1).clamp_min(1e-12);
            if ragged {
                let w: Vec<f32> = host(al.clone().no_grad().sum_dim(0).reshape([e]));
                for &k in ks {
                    off = off + outside_budget(m.clone(), &w, k as f32 * mean_w, t.fit_tokens) / (ks.len() * active) as f64;
                }
            } else {
                for &k in ks {
                    off = off + outside(m.clone(), k, t.fit_tokens) / (ks.len() * active) as f64;
                }
            }
            bal = bal + ((al.sum_dim(0) / cap as f64) - 1.0).powi_scalar(2).mean().reshape([1]) / active as f64;
        }
        let d = a.clone().select(0, Tensor::from_inner(ii.clone())) - a.select(0, Tensor::from_inner(jj.clone()));
        let coh = (d.powi_scalar(2).sum_dim(1) * Tensor::from_inner(ww.clone())).sum().reshape([1]) / f64::from(wsum);
        let loss = off.clone() + bal.clone() * lb + coh.clone() * lc;
        let grads = loss.backward();
        let gz = za.grad(&grads).expect("grouping gradient");
        m1 = m1 * 0.9 + gz.clone() * 0.1;
        m2 = m2 * 0.999 + gz.powi_scalar(2) * 0.001;
        let (b1, b2) = (1.0 - 0.9f64.powi(step as i32), 1.0 - 0.999f64.powi(step as i32));
        z = z - (m1.clone() / b1) / ((m2.clone() / b2).sqrt() + 1e-8) * rate;
        if step % 50 == 0 || step == steps {
            eprintln!(
                "learning the grouping, step {step}: outside the best 2/4/8 {:.1}%, balance {:.4}, curves {:.4}; on other text, outside the best 4 {:.1}%",
                100.0 * host(off.no_grad())[0],
                host(bal.no_grad())[0],
                host(coh.no_grad())[0],
                100.0 * measure(&z, &held, t.held_tokens)
            );
        }
    }
    let mut out = g;
    for l in 0..l_n {
        if rows[l].is_empty() {
            continue;
        }
        let sc = host(z.clone().slice([offset[l]..offset[l + 1], 0..e]));
        let mut hard = balanced(&sc, e, cap);
        if ragged {
            fill_min(&sc, &mut hard, e, min_w);
            pow2_widths(&sc, &mut hard, e, min_w);
        }
        for (c, &i) in rows[l].iter().enumerate() {
            out[l][i] = hard[c];
        }
    }
    out
}
