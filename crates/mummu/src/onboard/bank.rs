//! Expert banks from a GGUF into the shared pool: the one loader of every
//! routed mixture whose file stores a layer's experts as three stacked
//! tensors (`blk.N.ffn_{gate,up,down}_exps.weight`, `[in, out, experts]`).
//!
//! An expert is a window of the mapped file: the host multiplies its blocks
//! in place (the page cache is the only copy) and an accelerator holds them
//! in the same blocks ([`crate::nn::kquant::bank_params`]). Nothing is
//! expanded to f32 where native kernels exist.
//!
//! **Homes.** Each layer's experts live together, on the run device while it
//! has room and on the host from the first layer that does not fit. The room
//! is measured, not planned: free device memory is read again before every
//! layer, after the ones before it have landed, so another process's memory
//! and the allocator's own rounding are both in the number.

use std::sync::Arc;

use burn::module::Param;
use burn::tensor::{DType, Device, Tensor};
use rayon::prelude::*;

use crate::gguf::GgufFile;
use crate::nn::kquant::{self, KQuantWeight, Kind};
use crate::nn::{DeviceExpert, ExpertExec, ExpertWeights};
use crate::quant::QuantPolicy;

/// The share of an accelerator's memory left free of experts: the KV cache,
/// a prompt's transients and the kernels' scratch live there.
const RUN_SHARE: u64 = 8;

/// One projection of one layer: its tensor's name and `[in, out]`.
struct Part {
    name: String,
    inp: usize,
    out: usize,
    kind: Option<Kind>,
}

/// Layer `layer`'s three projections, checked against each other: `n`
/// experts each, `gate` and `up` alike, `down` the way back.
fn parts(f: &GgufFile, layer: usize, n: usize, hidden: usize) -> Result<[Part; 3], String> {
    let part = |p: &str| -> Result<Part, String> {
        let name = format!("blk.{layer}.ffn_{p}_exps.weight");
        let info = f.tensor(&name).ok_or_else(|| format!("GGUF has no {name}"))?;
        let dims: Vec<usize> = info.dims.iter().map(|&d| usize::try_from(d).map_err(|e| e.to_string())).collect::<Result<_, _>>()?;
        let &[inp, out, e] = dims.as_slice() else {
            return Err(format!("{name}: dims {dims:?}, want 3"));
        };
        if e != n {
            return Err(format!("{name}: {e} experts, the header says {n}"));
        }
        let kind = Kind::of(info.dtype).filter(|k| inp.is_multiple_of(k.block()));
        Ok(Part { name, inp, out, kind })
    };
    let [g, u, d] = [part("gate")?, part("up")?, part("down")?];
    if g.inp != hidden || (u.inp, u.out) != (g.inp, g.out) || (d.inp, d.out) != (g.out, g.inp) {
        return Err(format!(
            "layer {layer} experts: gate {}->{}, up {}->{}, down {}->{} on a hidden size of {hidden}",
            g.inp, g.out, u.inp, u.out, d.inp, d.out
        ));
    }
    Ok([g, u, d])
}

/// Bytes a layer's experts take on `device`.
fn row_bytes(f: &GgufFile, parts: &[Part; 3], n: usize, policy: QuantPolicy, device: &Device) -> Result<u64, String> {
    parts
        .iter()
        .map(|p| match p.kind.filter(|_| native_on(device, policy)) {
            Some(k) => Ok(kquant::KQuantWeight::new(k, p.out * n, p.inp, f.tensor_mapped(&p.name).map_err(|e| e.to_string())?)
                .map_or(0, |w| crate::nn::kquant_gpu::device_bytes(&w))),
            None => Ok((p.inp * p.out * n * 4) as u64),
        })
        .sum()
}

fn native_on(device: &Device, policy: QuantPolicy) -> bool {
    policy == QuantPolicy::Off && kquant::supported(device) && !crate::import::float_load()
}

/// Does `need` more fit on accelerator `device` now, leaving [`RUN_SHARE`]?
/// No reading means no room: an expert row can run on the host, an
/// allocation that fails cannot be taken back.
fn fits(device: &Device, need: u64) -> bool {
    // What was enqueued so far has to have landed to be counted.
    let _ = Device::sync(device);
    crate::vram::memory().is_some_and(|m| need <= m.headroom(m.total / RUN_SHARE))
}

/// Every routed expert of layers `0..layers` as pool units
/// (`[layer][expert]`), at home on `device` or on the host (module docs).
/// Native sites register under the file's weights id, so the
/// `weights-precision` knob covers them with the trunk. A `policy` other
/// than `Off` re-packs every expert at it instead of keeping the file's
/// blocks.
///
/// # Errors
/// A missing bank, one whose shape disagrees with the others or the header,
/// or a payload that does not read.
pub fn expert_rows(f: &GgufFile, layers: usize, n_experts: usize, hidden: usize, policy: QuantPolicy, device: &Device) -> Result<Vec<Vec<Arc<dyn ExpertExec>>>, String> {
    let host = crate::backend::cpu_device();
    let mut on_device = !crate::backend::is_flex(device);
    let mut rows = Vec::with_capacity(layers);
    let mut placed = 0usize;
    for layer in 0..layers {
        let parts = parts(f, layer, n_experts, hidden)?;
        on_device = on_device && fits(device, row_bytes(f, &parts, n_experts, policy, device)?);
        placed += usize::from(on_device);
        rows.push(row(f, &parts, n_experts, policy, if on_device { device } else { &host })?);
    }
    if !crate::backend::is_flex(device) && placed < layers {
        eprintln!("[mummu] experts of {placed} of {layers} layers fit on the accelerator; the other {} run on the host", layers - placed);
    }
    Ok(rows)
}

/// Bytes `t` holds: one a parameter packed (block scales aside), else its
/// float's.
fn held(t: &Tensor<2>) -> u64 {
    let n = t.dims().iter().product::<usize>() as u64;
    match t.dtype() {
        DType::QFloat(_) => n,
        d => n * d.size() as u64,
    }
}

fn row(f: &GgufFile, parts: &[Part; 3], n: usize, policy: QuantPolicy, device: &Device) -> Result<Vec<Arc<dyn ExpertExec>>, String> {
    let group = crate::auto::file_id(&f.path);
    let mut bytes = 0u64;
    let mut banks = Vec::with_capacity(3);
    for p in parts {
        let params: Vec<Param<Tensor<2>>> = if let Some(kind) = p.kind.filter(|_| native_on(device, policy)) {
            let blocks = f.tensor_mapped(&p.name).map_err(|e| e.to_string())?;
            bytes += blocks.len() as u64;
            let whole = KQuantWeight::new(kind, p.out * n, p.inp, blocks).ok_or_else(|| format!("{}: not whole {kind:?} blocks", p.name))?;
            kquant::bank_params(&whole, n, device, &group)
        } else {
            let values = f.read_tensor_f32(&p.name).map_err(|e| e.to_string())?;
            let ws: Vec<Tensor<2>> =
                values.par_chunks_exact(p.out * p.inp).map(|v| crate::import::packed_or_float(v, p.out, p.inp, policy, device)).collect();
            bytes += ws.iter().map(held).sum::<u64>();
            ws.into_iter().map(Param::from_tensor).collect()
        };
        banks.push(params.into_iter());
    }
    let [mut gate, mut up, mut down] = <[_; 3]>::try_from(banks).map_err(|_| "three projections")?;
    Ok((0..n)
        .map(|_| {
            let next = |b: &mut std::vec::IntoIter<Param<Tensor<2>>>| b.next().expect("one weight per expert");
            let weights = ExpertWeights { gate: next(&mut gate), up: next(&mut up), down: next(&mut down) };
            let tier = crate::tier::Tier { device: 0, precision: kquant::precision_of(&weights.gate) };
            Arc::new(DeviceExpert::new(weights, device.clone(), tier, bytes / n as u64)) as Arc<dyn ExpertExec>
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::tests::TestGguf;
    use crate::nn::kquant::tests::blocks;

    const N: usize = 3;
    const D: usize = 256;

    /// A one-layer file: gate / up `Q4_K`, down `Q6_K`, `experts` of them.
    fn file(up_out: usize) -> (std::path::PathBuf, GgufFile) {
        let (g, u, d) = (blocks(Kind::Q4K, N * D, D), blocks(Kind::Q4K, N * up_out, D), blocks(Kind::Q6K, N * D, D));
        let at = |n: usize| n.next_multiple_of(32);
        let (o1, o2) = (at(g.len()), at(at(g.len()) + u.len()));
        let mut payload = vec![0u8; o2 + d.len()];
        payload[..g.len()].copy_from_slice(&g);
        payload[o1..o1 + u.len()].copy_from_slice(&u);
        payload[o2..].copy_from_slice(&d);
        let dims = |out: usize| [D as u64, out as u64, N as u64];
        let bytes = TestGguf::new()
            .kv_str("general.architecture", "test")
            .tensor("blk.0.ffn_gate_exps.weight", &dims(D), 12, 0)
            .tensor("blk.0.ffn_up_exps.weight", &dims(up_out), 12, o1 as u64)
            .tensor("blk.0.ffn_down_exps.weight", &dims(D), 14, o2 as u64)
            .build_with_payload(&payload);
        let p = std::env::temp_dir().join(format!("mummu-bank-{}-{up_out}.gguf", std::process::id()));
        std::fs::write(&p, bytes).unwrap();
        let f = GgufFile::open(&p).unwrap();
        (p, f)
    }

    /// Every expert of the file is a pool unit holding its own native
    /// blocks, computing what its dequantized weights compute.
    #[test]
    fn rows_run_the_files_own_blocks() {
        let device = crate::backend::cpu_device();
        let (p, f) = file(D);
        let rows = expert_rows(&f, 1, N, D, QuantPolicy::Off, &device).unwrap();
        let float = crate::import::with_float_load(|| expert_rows(&f, 1, N, D, QuantPolicy::Off, &device)).unwrap();
        assert_eq!((rows.len(), rows[0].len()), (1, N));
        let native: u64 = rows[0].iter().map(|e| e.resident_bytes()).sum();
        assert_eq!(native, (2 * N * D * 144 + N * D * 210) as u64, "file bytes, not f32");
        let x: Vec<f32> = (0..D).map(|i| ((i * 37 % 101) as f32 - 50.0) / 500.0).collect();
        for e in 0..N {
            let (a, b) = (rows[0][e].run(&x, 1, D), float[0][e].run(&x, 1, D));
            let scale = b.iter().fold(0f32, |m, v| m.max(v.abs()));
            assert!(scale > 0.0);
            for (a, b) in a.iter().zip(&b) {
                assert!((a - b).abs() <= 0.05 * scale, "expert {e}: {a} vs {b} (scale {scale})");
            }
        }
        std::fs::remove_file(p).unwrap();
    }

    #[test]
    fn a_bank_that_disagrees_is_refused() {
        let device = crate::backend::cpu_device();
        let (p, f) = file(D / 2);
        assert!(expert_rows(&f, 1, N, D, QuantPolicy::Off, &device).is_err(), "up is narrower than gate");
        assert!(expert_rows(&f, 1, N + 1, D, QuantPolicy::Off, &device).is_err(), "the header's expert count");
        assert!(expert_rows(&f, 2, N, D, QuantPolicy::Off, &device).is_err(), "a missing layer");
        std::fs::remove_file(p).unwrap();
    }
}
