//! Splines with more dimensions: besides how hard a neuron fires, each curve
//! carries the angle of attack at which the state meets the neuron, through
//! each of its two ways in (gate and up): the cosine between the normed state
//! and the neuron's input weights. A curve then has to match a neuron in all
//! three, on every token, and is fitted (back-propagation) where each of the
//! three moves the answers: the gradient by firing, taken back through the
//! neuron's own gate to its angles.

use rayon::prelude::*;

use super::teacher::Act;
use super::trace::Traced;

fn erf(x: f32) -> f32 {
    // Abramowitz and Stegun 7.1.26
    let t = 1.0 / (1.0 + 0.327_591_1 * x.abs());
    let y = 1.0 - (((((1.061_405_4 * t - 1.453_152_1) * t) + 1.421_413_7) * t - 0.284_496_74) * t + 0.254_829_6) * t * (-x * x).exp();
    y.copysign(x)
}

fn act(a: Act, g: f32) -> f32 {
    match a {
        Act::Gelu => 0.5 * g * (1.0 + erf(g / std::f32::consts::SQRT_2)),
        Act::Silu => g / (1.0 + (-g).exp()),
        Act::GeluTanh => {
            let k = (2.0f32 / std::f32::consts::PI).sqrt();
            0.5 * g * (1.0 + (k * (g + 0.044_715 * g * g * g)).tanh())
        }
        Act::Linear => g,
        Act::Tanh => g.tanh(),
        Act::PerLayer(_) => unreachable!("resolved per layer"),
    }
}

fn slope(a: Act, g: f32) -> f32 {
    match a {
        Act::Gelu => 0.5 * (1.0 + erf(g / std::f32::consts::SQRT_2)) + g * (-0.5 * g * g).exp() / (2.0 * std::f32::consts::PI).sqrt(),
        Act::Silu => {
            let s = 1.0 / (1.0 + (-g).exp());
            s * (1.0 + g * (1.0 - s))
        }
        Act::GeluTanh => {
            let k = (2.0f32 / std::f32::consts::PI).sqrt();
            let u = k * (g + 0.044_715 * g * g * g);
            let th = u.tanh();
            0.5 * (1.0 + th) + 0.5 * g * (1.0 - th * th) * k * (1.0 + 3.0 * 0.044_715 * g * g)
        }
        Act::Linear => 1.0,
        Act::Tanh => 1.0 - g.tanh().powi(2),
        Act::PerLayer(_) => unreachable!("resolved per layer"),
    }
}

/// Each row of length one (or zero).
fn unit(r: &mut [f32]) {
    let l = r.iter().map(|v| v * v).sum::<f32>().sqrt();
    if l > 0.0 {
        r.iter_mut().for_each(|v| *v /= l);
    }
}

/// Three blocks per neuron and token: firing (times its output weights'
/// length), the gate angle and the up angle, each row of a block of length
/// `w[b]`; and the back-propagated weights for each block.
fn blocks(t: &Traced, a: Act, held: bool, w: [f32; 3]) -> (Vec<f32>, Vec<f32>) {
    let n = t.total();
    let layer_of = t.layer_of();
    let (fire, grad, gate, up, xlen, tok) =
        if held { (&t.held, &t.gheld, &t.gate_held, &t.up_held, &t.xlen_held, t.held_tokens) } else { (&t.fit, &t.gfit, &t.gate_fit, &t.up_fit, &t.xlen_fit, t.fit_tokens) };
    let mut out = vec![0.0f32; n * 3 * tok];
    let mut wt = vec![0.0f32; if grad.is_empty() { 0 } else { n * 3 * tok }];
    let has_grad = !grad.is_empty();
    let fill = |i: usize, o: &mut [f32], wr: Option<&mut [f32]>| {
        let l = layer_of[i];
        for s in 0..tok {
            let q = i * tok + s;
            let xl = xlen[l * tok + s].max(1e-12);
            o[s] = fire[q] * t.down[i];
            o[tok + s] = gate[q] / (xl * t.gate_len[i].max(1e-12));
            o[2 * tok + s] = up[q] / (xl * t.up_len[i].max(1e-12));
        }
        for (b, wb) in w.iter().enumerate() {
            let r = &mut o[b * tok..(b + 1) * tok];
            unit(r);
            r.iter_mut().for_each(|v| *v *= wb);
        }
        if let Some(wr) = wr {
            for s in 0..tok {
                let q = i * tok + s;
                let xl = xlen[l * tok + s].max(1e-12);
                let gf = grad[q];
                wr[s] = gf.abs();
                // d answers / d cos = d answers / d fire * d fire / d pre-activation * d pre-activation / d cos
                if a.ungated() {
                    // Ungated: gate and up are the one pre-activation.
                    wr[tok + s] = (gf * slope(a.at(l), up[q])).abs() * xl * t.up_len[i];
                    wr[2 * tok + s] = wr[tok + s];
                } else {
                    wr[tok + s] = (gf * up[q] * slope(a, gate[q])).abs() * xl * t.gate_len[i];
                    wr[2 * tok + s] = (gf * act(a, gate[q])).abs() * xl * t.up_len[i];
                }
            }
            for b in 0..3 {
                let r = &mut wr[b * tok..(b + 1) * tok];
                let ms = (r.iter().map(|v| v * v).sum::<f32>() / tok as f32).sqrt();
                if ms > 0.0 {
                    r.iter_mut().for_each(|v| *v /= ms);
                }
            }
        }
    };
    if has_grad {
        out.par_chunks_mut(3 * tok).zip(wt.par_chunks_mut(3 * tok)).enumerate().for_each(|(i, (o, wr))| fill(i, o, Some(wr)));
    } else {
        out.par_chunks_mut(3 * tok).enumerate().for_each(|(i, o)| fill(i, o, None));
    }
    (out, wt)
}

/// `t` with splines of three dimensions in place of one: firing and the two
/// angles of attack, laid out as three blocks of tokens per neuron (the
/// output weights' length already in the firing block, so `down` is one).
#[must_use]
pub fn with_angles(t: Traced, a: Act, w: [f32; 3]) -> Traced {
    let (fit, gfit) = blocks(&t, a, false, w);
    let (held, gheld) = blocks(&t, a, true, w);
    let n = t.total();
    Traced {
        layers: t.layers,
        inter: t.inter,
        units: t.units.clone(),
        fit,
        fit_tokens: 3 * t.fit_tokens,
        held,
        held_tokens: 3 * t.held_tokens,
        first: t.first,
        down: vec![1.0; n],
        gfit,
        gheld,
        gate_fit: Vec::new(),
        gate_held: Vec::new(),
        up_fit: Vec::new(),
        up_held: Vec::new(),
        xlen_fit: Vec::new(),
        xlen_held: Vec::new(),
        gate_len: Vec::new(),
        up_len: Vec::new(),
    }
}
