//! Graph-wide diagnostics, all switched by `MUMMU_TRACE` (see
//! [`crate::trace`]): `graph`, `layer`, `teacher=<dir>`, `pool`. What used to live inside individual models'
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
