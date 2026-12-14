//! Graph-wide diagnostics, all switched by `MUMMU_TRACE` (see
//! [`crate::trace`]): `graph`, `layer`, `teacher=<dir>`, `pool`,
//! `residual`, `lookahead`. What used to live inside individual models'
//! private forwards, available to every graph.

use burn::tensor::{Device, Tensor};

/// `MUMMU_TRACE=graph`: print the named intermediates llama.cpp's
/// `llama-eval-callback` prints (whole-tensor sum, last-token first/last 3
/// values per stream), so a parity failure can be walked to the FIRST op
/// that diverges instead of guessed at. One env read per process.
pub fn trace_enabled() -> bool {
    crate::trace::on("graph")
}

/// Print one `[b, t, W]` intermediate: the sum over every element, then the
/// last token's `W / groups`-wide slices (stream-major for HC tensors) as
/// the first and last three values at 4 decimals — the reference summary's
/// format. Call only under [`trace_enabled`] (it reads the tensor back).
pub fn trace3(name: &str, x: &Tensor<3>, groups: usize) {
    let [batch, tokens, width] = x.dims();
    let vals = x
        .clone()
        .into_data()
        .convert::<f32>()
        .try_into_vec::<f32>()
        .expect("trace readback");
    let sum: f64 = vals.iter().map(|&v| f64::from(v)).sum();
    eprintln!("[graph-trace] {name}: ne=[{batch}, {tokens}, {width}] sum={sum:.6}");
    let last = &vals[(batch * tokens - 1) * width..];
    let group_width = width / groups.max(1);
    for group in 0..groups.max(1) {
        let slice = &last[group * group_width..(group + 1) * group_width];
        let fmt = |v: &[f32]| {
            v.iter()
                .map(|val| format!("{val:.4}"))
                .collect::<Vec<_>>()
                .join(", ")
        };
        if slice.len() <= 6 {
            eprintln!("[graph-trace]   [{}]", fmt(slice));
        } else {
            eprintln!(
                "[graph-trace]   [{}, ..., {}]",
                fmt(&slice[..3]),
                fmt(&slice[slice.len() - 3..])
            );
        }
    }
}


/// Allocator trace on? (`MUMMU_TRACE=pool`): every prefill span samples the
/// accelerator's pool after each node there and reports the peaks — what a
/// request's working set really is, against what the pool keeps. Each
/// sample waits for the device, so this slows prefill; diagnosis only.
pub fn pool_trace() -> bool {
    crate::trace::on("pool")
}

/// One forward span's pool readings on its accelerator.
#[derive(Default)]
pub struct PoolTrace {
    device: Option<Device>,
    start: (u64, u64),
    peak: (u64, u64),
}

impl PoolTrace {
    /// Sample `device` if it is an accelerator: `(reserved, in_use)`.
    pub fn sample(&mut self, device: &Device) {
        if crate::backend::is_flex(device) {
            return;
        }
        let Some(u) = device.memory_pool_usage() else {
            return;
        };
        let now = (u.bytes_reserved, u.bytes_in_use);
        if self.device.is_none() {
            self.device = Some(device.clone());
            self.start = now;
        }
        self.peak = (self.peak.0.max(now.0), self.peak.1.max(now.1));
    }

    pub fn report(&mut self, t: usize, past: usize) {
        let Some(device) = self.device.clone() else {
            return;
        };
        self.sample(&device);
        let mib = |b: u64| b >> 20;
        eprintln!(
            "[mummu] pool trace: span of {t} at {past}: reserved {} -> peak {} MiB, in use {} -> peak {} MiB",
            mib(self.start.0),
            mib(self.peak.0),
            mib(self.start.1),
            mib(self.peak.1),
        );
    }
}

/// Residual-geometry probe on? (`MUMMU_TRACE=residual`).
pub fn residual_probe() -> bool {
    crate::trace::on("residual")
}

/// Radial lookahead verify on? (`MUMMU_TRACE=lookahead`).
pub fn lookahead_verify() -> bool {
    crate::trace::on("lookahead")
}

fn sum(t: Tensor<3>) -> f32 {
    t.sum().into_data().convert::<f32>().try_to_vec::<f32>().map_or(f32::NAN, |v| v[0])
}

/// Residual-geometry probe: the radial split
/// `N(a+b) = alpha*N(a) + rstd(a+b)*(g.*b_perp)` is exact, so lookahead's
/// commit-mode viability is the size of `b_perp` against `a` — measured,
/// not argued. `a` is the local prefix `x + ffn`, `remote` the late piece.
pub fn residual_probe_report(layer: usize, a: Tensor<3>, remote: &Tensor<3>) {
    let dot = sum(a.clone().mul(remote.clone()));
    let na2 = sum(a.clone().mul(a));
    let nb2 = sum(remote.clone().mul(remote.clone()));
    if na2 > 0.0 {
        let sigma = 1.0 + dot / na2;
        let bperp2 = (nb2 - dot * dot / na2).max(0.0);
        let twice_dot = 2.0 * dot;
        let alpha = sigma * (na2 / (na2 + nb2 + twice_dot).max(1e-12)).sqrt();
        eprintln!(
            "[residual-probe] layer={layer} b_over_a={:.4} bperp_over_a={:.4} alpha_minus_1={:+.5}",
            (nb2 / na2).sqrt(),
            (bperp2 / na2).sqrt(),
            alpha - 1.0,
        );
    }
}

/// Lookahead verify tally: per verified layer, the cosine of the
/// speculative next-FFN input (computed on the local prefix while the
/// remote FFN drained) against the exact one.
#[derive(Default)]
pub struct LookaheadTally {
    pub n: usize,
    pub worst_cos: f64,
    pub sum_cos: f64,
}

impl LookaheadTally {
    pub fn add(&mut self, spec: &Tensor<3>, exact: &Tensor<3>) {
        let dot = f64::from(sum(spec.clone().mul(exact.clone())));
        let na = f64::from(sum(spec.clone().mul(spec.clone()))).sqrt();
        let nb = f64::from(sum(exact.clone().mul(exact.clone()))).sqrt();
        let c = dot / (na * nb).max(1e-30);
        if self.n == 0 || c < self.worst_cos {
            self.worst_cos = c;
        }
        self.n += 1;
        self.sum_cos += c;
    }

    pub fn report(&self) {
        if self.n > 0 {
            eprintln!(
                "[lookahead-verify] {} layers: mean cos {:.6}, worst {:.6}",
                self.n,
                self.sum_cos / self.n as f64,
                self.worst_cos
            );
        }
    }
}
