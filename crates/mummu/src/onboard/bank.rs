//! Expert banks from a GGUF into the shared pool: the one loader of every
//! routed mixture whose file stores a layer's experts as three stacked
//! tensors (`blk.N.ffn_{gate,up,down}_exps.weight`, `[in, out, experts]`).
//!
//! An expert is a window of the mapped file: the host multiplies its blocks
//! in place (the page cache is the only copy). Nothing is expanded to f32
//! where native kernels exist, and nothing goes to an accelerator here:
//! [`super::place`] decides that once the whole graph is known.

use std::sync::Arc;

use burn::module::Param;
use burn::tensor::{DType, Device, Tensor};
use rayon::prelude::*;

use crate::gguf::{GgmlType, GgufFile, GgufTensorInfo};
use crate::nn::kquant::{self, KQuantWeight, Kind};
use crate::nn::packed::{FloatRows, Mat};
use crate::nn::{Activation, DeviceExpert, ExpertExec, ExpertWeights};
use crate::quant::QuantPolicy;

/// One projection of one layer: its tensor's name and `[in, out]`. A bank
/// whose experts are tensors of their own has their names instead
/// (`ffn_gate_exps.7.weight`).
struct Part {
    name: String,
    each: Vec<String>,
    inp: usize,
    out: usize,
    kind: Option<Kind>,
    /// Of a fused gate/up bank (`ffn_gate_up_exps`): which half of each
    /// expert's rows is this part's (0 gate, 1 up).
    half: Option<usize>,
}

/// The three projections of `layer` (`blk.7`), checked against each other: `n`
/// experts each, `gate` and `up` alike, `down` the way back.
fn parts(f: &GgufFile, layer: &str, n: usize, hidden: usize) -> Result<[Part; 3], String> {
    let part = |p: &str| -> Result<Part, String> {
        let name = format!("{layer}.ffn_{p}_exps.weight");
        let each: Vec<String> = (0..n).map(|e| format!("{layer}.ffn_{p}_exps.{e}.weight")).collect();
        if f.tensor(&name).is_none() && f.tensor(&each[0]).is_some() {
            let dims = &f.tensor(&each[0]).expect("just seen").dims;
            if let Some(e) = each.iter().find(|e| f.tensor(e).is_none_or(|t| t.dims != *dims)) {
                return Err(format!("{e}: missing, or not shaped as the other experts"));
            }
            let &[inp, out] = dims.as_slice() else { return Err(format!("{}: dims {dims:?}, want 2", each[0])) };
            let size = |d: u64| usize::try_from(d).map_err(|e| e.to_string());
            return Ok(Part { name, each, inp: size(inp)?, out: size(out)?, kind: None, half: None });
        }
        let info = f.tensor(&name).ok_or_else(|| format!("GGUF has no {name}"))?;
        let dims: Vec<usize> = info.dims.iter().map(|&d| usize::try_from(d).map_err(|e| e.to_string())).collect::<Result<_, _>>()?;
        let &[inp, out, e] = dims.as_slice() else {
            return Err(format!("{name}: dims {dims:?}, want 3"));
        };
        if e != n {
            return Err(format!("{name}: {e} experts, the header says {n}"));
        }
        let kind = crate::nn::kquant::Kind::of(info.dtype).filter(|k| inp.is_multiple_of(k.block()));
        Ok(Part { name, each: Vec::new(), inp, out, kind, half: None })
    };
    // Gate and up in one bank (Gemma 4's mixture): each expert's rows are
    // its gate units, then its up units.
    let fused = f.tensor(&format!("{layer}.ffn_gate_exps.weight")).is_none() && f.tensor(&format!("{layer}.ffn_gate_up_exps.weight")).is_some();
    let [g, u, d] = if fused {
        let name = format!("{layer}.ffn_gate_up_exps.weight");
        let info = f.tensor(&name).expect("just seen");
        let dims: Vec<usize> = info.dims.iter().map(|&d| usize::try_from(d).map_err(|e| e.to_string())).collect::<Result<_, _>>()?;
        let &[inp, units, e] = dims.as_slice() else { return Err(format!("{name}: dims {dims:?}, want 3")) };
        if e != n || !units.is_multiple_of(2) {
            return Err(format!("{name}: {e} experts of {units} gate/up units, the header says {n}"));
        }
        let kind = crate::nn::kquant::Kind::of(info.dtype).filter(|k| inp.is_multiple_of(k.block()));
        let half = |h: usize| Part { name: name.clone(), each: Vec::new(), inp, out: units / 2, kind, half: Some(h) };
        [half(0), half(1), part("down")?]
    } else {
        [part("gate")?, part("up")?, part("down")?]
    };
    if g.inp != hidden || (u.inp, u.out) != (g.inp, g.out) || (d.inp, d.out) != (g.out, g.inp) {
        return Err(format!(
            "{layer} experts: gate {}->{}, up {}->{}, down {}->{} on a hidden size of {hidden}",
            g.inp, g.out, u.inp, u.out, d.inp, d.out
        ));
    }
    Ok([g, u, d])
}

fn native_on(device: &Device, policy: QuantPolicy) -> bool {
    policy == QuantPolicy::Off && kquant::supported(device) && !crate::import::float_load()
}

/// Every routed expert of layers `0..layers` as pool units
/// (`[layer][expert]`), at home on the host. Native sites register under the
/// file's weights id, so the `weights-precision` knob covers them with the
/// trunk. `act` is on every expert's gate. A `policy` other than `Off` re-packs every expert at it instead of
/// keeping the file's blocks.
///
/// # Errors
/// A missing bank, one whose shape disagrees with the others or the header,
/// or a payload that does not read.
pub fn expert_rows(f: &GgufFile, layers: usize, n_experts: usize, hidden: usize, act: Activation, policy: QuantPolicy) -> Result<Vec<Vec<Arc<dyn ExpertExec>>>, String> {
    (0..layers).map(|l| expert_row(f, &format!("blk.{l}"), n_experts, hidden, act, policy)).collect()
}

/// The row of [`expert_rows`] of `layer`, as the file names it (`blk.7`).
///
/// # Errors
/// As [`expert_rows`].
pub fn expert_row(f: &GgufFile, layer: &str, n_experts: usize, hidden: usize, act: Activation, policy: QuantPolicy) -> Result<Vec<Arc<dyn ExpertExec>>, String> {
    row(f, &parts(f, layer, n_experts, hidden)?, n_experts, act, policy)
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

fn row(f: &GgufFile, parts: &[Part; 3], n: usize, act: Activation, policy: QuantPolicy) -> Result<Vec<Arc<dyn ExpertExec>>, String> {
    let device = &crate::backend::cpu_device();
    let group = crate::auto::file_id(&f.path);
    let mut bytes = 0u64;
    let mut banks = Vec::with_capacity(3);
    for p in parts {
        let params: Vec<Param<Tensor<2>>> = if let Some(kind) = p.kind.filter(|_| native_on(device, policy)) {
            let blocks = f.tensor_blocks(&p.name).map_err(|e| e.to_string())?.ok_or("no native blocks")?;
            bytes += blocks.len() as u64 / if p.half.is_some() { 2 } else { 1 };
            let blocks = match p.half {
                None => blocks,
                Some(h) => {
                    // Each expert's half, gathered so the bank is whole.
                    let row = blocks.len() / (2 * p.out * n);
                    let mut kept = Vec::with_capacity(blocks.len() / 2);
                    for e in 0..n {
                        let at = (e * 2 * p.out + h * p.out) * row;
                        kept.extend_from_slice(&blocks[at..at + p.out * row]);
                    }
                    kept.into()
                }
            };
            let whole = KQuantWeight::new(kind, p.out * n, p.inp, blocks).ok_or_else(|| format!("{}: not whole {kind:?} blocks", p.name))?;
            kquant::bank_params(&whole, n, &group)
        } else {
            let read = |name: &String| f.read_tensor_f32(name).map_err(|e| e.to_string());
            let values = if p.each.is_empty() { read(&p.name)? } else { p.each.iter().map(read).collect::<Result<Vec<_>, _>>()?.concat() };
            let values = match p.half {
                None => values,
                Some(h) => values.chunks_exact(2 * p.out * p.inp).flat_map(|v| v[h * p.out * p.inp..(h + 1) * p.out * p.inp].iter().copied()).collect(),
            };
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
            let weights = ExpertWeights { gate: next(&mut gate), up: next(&mut up), down: next(&mut down), act };
            let tier = crate::tier::Tier { device: 0, precision: kquant::precision_of(&weights.gate) };
            Arc::new(DeviceExpert::new(weights, device.clone(), tier, bytes / n as u64)) as Arc<dyn ExpertExec>
        })
        .collect())
}

/// The matrix `t` of `f` in the type the file has it in: a view of the mapped
/// file wherever the kernels read that type ([`crate::nn::packed`]). Under
/// [`crate::import::with_float_load`] its values, for a reference.
///
/// # Errors
/// A type no kernel multiplies, or a payload that does not read.
pub(super) fn mat(f: &GgufFile, t: &GgufTensorInfo) -> Result<Mat, String> {
    let &[inp, out] = t.dims.as_slice() else { return Err(format!("'{}' is {:?}, not a matrix", t.name, t.dims)) };
    let size = |d: u64| usize::try_from(d).map_err(|e| e.to_string());
    let (inp, out) = (size(inp)?, size(out)?);
    let e = |e: crate::gguf::GgufError| e.to_string();
    if crate::import::float_load() {
        return Ok(Mat::Floats(FloatRows::of(&f.read_tensor_f32(&t.name).map_err(e)?, out, inp)));
    }
    let float = match t.dtype {
        GgmlType::F32 => Some(DType::F32),
        GgmlType::F16 => Some(DType::F16),
        GgmlType::BF16 => Some(DType::BF16),
        _ => None,
    };
    let got = if let Some(dtype) = float {
        FloatRows::new(dtype, out, inp, f.tensor_mapped(&t.name).map_err(e)?).map(Mat::Floats)
    } else {
        match crate::nn::kquant::Kind::of(t.dtype).zip(f.tensor_blocks(&t.name).map_err(e)?) {
            Some((kind, blocks)) => KQuantWeight::new(kind, out, inp, blocks).map(Mat::Blocks),
            None => return Err(format!("{}: '{}' is stored as {}: experts end to end run as f32, f16, bf16, Q8_0, Q4_0, Q5_0, Q4_K, Q5_K or Q6_K", super::mixture::named(f), t.name, t.dtype.canonical_name())),
        }
    };
    got.ok_or_else(|| format!("{}: '{}' is not {out} rows of {inp} {} values", super::mixture::named(f), t.name, t.dtype.canonical_name()))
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
        // One file a call: tests run side by side and each deletes its own.
        static FILES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let n = FILES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("mummu-bank-{}-{n}.gguf", std::process::id()));
        std::fs::write(&p, bytes).unwrap();
        let f = GgufFile::open(&p).unwrap();
        (p, f)
    }

    /// Every expert of the file is a pool unit holding its own native
    /// blocks, computing what its dequantized weights compute.
    #[test]
    fn rows_run_the_files_own_blocks() {
        let (p, f) = file(D);
        let rows = expert_rows(&f, 1, N, D, Activation::Silu, QuantPolicy::Off).unwrap();
        let float = crate::import::with_float_load(|| expert_rows(&f, 1, N, D, Activation::Silu, QuantPolicy::Off)).unwrap();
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

    /// Loading puts nothing on the accelerator; a row partly or wholly
    /// resident there computes what it computes at home, whichever experts
    /// are there and after changing them; dropping it gives the bytes back.
    #[test]
    fn a_resident_part_of_a_row_computes_the_same() {
        use crate::nn::{ExpertPool, Routing};
        let host = crate::backend::cpu_device();
        let Some(gpu) = crate::auto::accelerator(&host).filter(kquant::supported) else { return };
        let (p, f) = file(D);
        let pool = ExpertPool::new(expert_rows(&f, 1, N, D, Activation::Silu, QuantPolicy::Off).unwrap());
        assert!((0..N).all(|e| pool.home(0, e).on_host()) && pool.resident_bytes() == 0);
        for bt in [1usize, 3] {
            // Every token runs two experts.
            let mut per_expert = vec![(Vec::new(), Vec::new()); N];
            for r in 0..bt {
                for (s, w) in [(0, 0.75f32), (1, 0.25)] {
                    let e: &mut (Vec<i32>, Vec<f32>) = &mut per_expert[(r + s) % N];
                    e.0.push(i32::try_from(r).unwrap());
                    e.1.push(w);
                }
            }
            let routing = Routing { tokens: bt, per_expert };
            let x: Vec<f32> = (0..bt * D).map(|i| ((i * 37 % 101) as f32 - 50.0) / 500.0).collect();
            let run = |on: &Device| {
                let xt = Tensor::<2>::from_data(burn::tensor::TensorData::new(x.clone(), [bt, D]), (on, crate::backend::float_dtype(on)));
                let y = pool.run_layer(0, xt, &routing);
                assert_eq!(y.device(), *on, "the result comes back to the caller");
                y.into_data().convert::<f32>().try_into_vec::<f32>().unwrap()
            };
            pool.set_resident(0, &[], &gpu).unwrap();
            let want = run(&host);
            let scale = want.iter().fold(0f32, |m, v| m.max(v.abs()));
            for set in [&[][..], &[0], &[2, 1], &[1], &[0, 1, 2]] {
                pool.set_resident(0, set, &gpu).unwrap();
                assert_eq!(pool.resident_bytes(), set.len() as u64 * pool.unit_device_bytes(0));
                for (a, b) in run(&gpu).iter().zip(&want) {
                    // The host multiplies in 8-bit integers where that is
                    // faster: its own rounding, not placement's.
                    assert!((a - b).abs() <= 0.03 * scale, "{set:?} resident, {bt} rows: {a} vs {b} (scale {scale})");
                }
            }
        }
        std::fs::remove_file(p).unwrap();
    }

    #[test]
    fn a_bank_that_disagrees_is_refused() {
        let (p, f) = file(D / 2);
        assert!(expert_rows(&f, 1, N, D, Activation::Silu, QuantPolicy::Off).is_err(), "up is narrower than gate");
        assert!(expert_rows(&f, 1, N + 1, D, Activation::Silu, QuantPolicy::Off).is_err(), "the header's expert count");
        assert!(expert_rows(&f, 2, N, D, Activation::Silu, QuantPolicy::Off).is_err(), "a missing layer");
        std::fs::remove_file(p).unwrap();
    }
}

