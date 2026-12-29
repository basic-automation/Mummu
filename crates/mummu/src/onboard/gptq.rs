//! Calibration-quantized HF checkpoints — GPTQ, AWQ, and the
//! compressed-tensors `pack-quantized` layout that covers both — read by
//! dequantizing each packed linear into the float weight the loader already
//! takes ([`super::hf`] holds the bytes in memory, as it does a `PyTorch`
//! state dict; import then re-quantizes into the runner's own scheme, so no
//! second quantized form is kept). A variant this does not read is refused
//! by name, never guessed at: Marlin packing, AWQ's GEMV layout, a
//! `quant_method` that is none of the three.

use std::path::Path;

use serde_json::Value;

/// Which packed layout a checkpoint's linears are in, and how wide.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Quant {
    pub kind: Kind,
    pub bits: u32,
    /// Inputs sharing one scale/zero; `None` is one group for the whole row.
    pub group_size: Option<usize>,
    /// No zero point is stored; the zero is `2^(bits-1)`.
    pub symmetric: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Gptq,
    Awq,
    Compressed,
}

impl Kind {
    /// The packed tensor's suffix; its companions share the prefix.
    pub fn packed(self) -> &'static str {
        match self {
            Self::Compressed => ".weight_packed",
            _ => ".qweight",
        }
    }
}

/// The quant config of the checkpoint in `dir`, from `config.json`'s
/// `quantization_config` or the sidecar file older exports ship
/// (`quantize_config.json` for GPTQ, `quant_config.json` for AWQ).
/// `Ok(None)` is an ordinary float checkpoint.
///
/// # Errors
/// A `quant_method` or variant no reader here takes, named.
pub fn config(dir: &Path, config: &Value) -> Result<Option<Quant>, String> {
    if let Some(q) = config.get("quantization_config").filter(|q| q.is_object()) {
        return parse(q, None).map(Some);
    }
    for (file, method) in [("quantize_config.json", "gptq"), ("quant_config.json", "awq")] {
        let path = dir.join(file);
        if path.is_file() {
            let bytes = std::fs::read(&path).map_err(|e| format!("{file}: {e}"))?;
            let q: Value = serde_json::from_slice(&bytes).map_err(|e| format!("{file}: {e}"))?;
            return parse(&q, Some(method)).map(Some);
        }
    }
    Ok(None)
}

fn parse(q: &Value, method: Option<&str>) -> Result<Quant, String> {
    let method = q.get("quant_method").and_then(Value::as_str).or(method).ok_or("quantization_config has no quant_method")?;
    let num = |k: &str| q.get(k).and_then(Value::as_u64);
    let group = |v: Option<i64>| match v {
        None | Some(-1) => Ok(None),
        Some(g) if g > 0 => Ok(Some(g as usize)),
        Some(g) => Err(format!("group_size {g} is not a width")),
    };
    match method {
        "gptq" => {
            if q.get("is_marlin_format").and_then(Value::as_bool) == Some(true) {
                return Err("GPTQ in Marlin packing is not read here; re-export as plain GPTQ".into());
            }
            if let Some(f) = q.get("checkpoint_format").and_then(Value::as_str).filter(|f| *f != "gptq") {
                return Err(format!("GPTQ checkpoint_format '{f}' is not read here; only plain 'gptq' is"));
            }
            let bits = num("bits").unwrap_or(4) as u32;
            if ![4, 8].contains(&bits) {
                return Err(format!("GPTQ at {bits} bits is not read here; 4 and 8 are"));
            }
            Ok(Quant { kind: Kind::Gptq, bits, group_size: group(q.get("group_size").and_then(Value::as_i64).or(Some(128)))?, symmetric: q.get("sym").and_then(Value::as_bool) == Some(true) })
        }
        "awq" => {
            if let Some(v) = q.get("version").and_then(Value::as_str).filter(|v| !v.eq_ignore_ascii_case("gemm")) {
                return Err(format!("AWQ version '{v}' is not read here; only the GEMM layout is"));
            }
            let bits = num("bits").unwrap_or(4) as u32;
            if bits != 4 {
                return Err(format!("AWQ at {bits} bits is not read here; 4 is"));
            }
            Ok(Quant { kind: Kind::Awq, bits, group_size: group(q.get("group_size").and_then(Value::as_i64).or(Some(128)))?, symmetric: q.get("zero_point").and_then(Value::as_bool) == Some(false) })
        }
        "compressed-tensors" => {
            let format = q.get("format").and_then(Value::as_str).unwrap_or("");
            if format != "pack-quantized" {
                return Err(format!("compressed-tensors format '{format}' is not read here; only 'pack-quantized' is"));
            }
            let groups = q.get("config_groups").and_then(Value::as_object).ok_or("compressed-tensors config has no config_groups")?;
            if groups.len() != 1 {
                return Err(format!("compressed-tensors with {} config_groups is not read here; one is", groups.len()));
            }
            let w = groups.values().next().and_then(|g| g.get("weights")).ok_or("compressed-tensors config_group has no weights")?;
            if let Some(t) = w.get("type").and_then(Value::as_str).filter(|t| *t != "int") {
                return Err(format!("compressed-tensors weights of type '{t}' are not read here; 'int' is"));
            }
            let bits = w.get("num_bits").and_then(Value::as_u64).unwrap_or(4) as u32;
            if ![4, 8].contains(&bits) {
                return Err(format!("compressed-tensors at {bits} bits is not read here; 4 and 8 are"));
            }
            let strategy = w.get("strategy").and_then(Value::as_str).unwrap_or("group");
            let group_size = match strategy {
                "group" => group(w.get("group_size").and_then(Value::as_i64).or(Some(128)))?,
                "channel" | "tensor" => None,
                other => return Err(format!("compressed-tensors strategy '{other}' is not read here")),
            };
            Ok(Quant { kind: Kind::Compressed, bits, group_size, symmetric: w.get("symmetric").and_then(Value::as_bool) == Some(true) })
        }
        other => Err(format!("quant_method '{other}' is not read here; gptq, awq and compressed-tensors pack-quantized are")),
    }
}

/// One packed linear's companions, as read off the shards. Shapes are the
/// tensors' own; `scales` already floats.
pub struct Packed<'a> {
    pub qweight: &'a [i32],
    pub qweight_shape: [usize; 2],
    pub qzeros: Option<(&'a [i32], [usize; 2])>,
    pub scales: &'a [f32],
    pub scales_shape: [usize; 2],
    /// GPTQ's group of each input row (activation order), when stored.
    pub g_idx: Option<&'a [i32]>,
}

/// The float weight `[out, in]` row-major a packed linear stands for.
///
/// # Errors
/// Shapes that do not describe one matrix at the config's width, named.
pub fn dequantize(quant: &Quant, name: &str, p: &Packed) -> Result<(Vec<f32>, [usize; 2]), String> {
    let bad = |why: String| format!("'{name}': {why}");
    let pack = (32 / quant.bits) as usize;
    let mask = (1i64 << quant.bits) - 1;
    let sym_zero = (1i64 << (quant.bits - 1)) as f32;
    // (in, out) and where each packed word sits, per layout.
    let (inputs, outputs) = match quant.kind {
        Kind::Gptq => (p.qweight_shape[0] * pack, p.qweight_shape[1]),
        Kind::Awq => (p.qweight_shape[0], p.qweight_shape[1] * pack),
        Kind::Compressed => (p.qweight_shape[1] * pack, p.qweight_shape[0]),
    };
    if p.qweight.len() != p.qweight_shape[0] * p.qweight_shape[1] {
        return Err(bad(format!("qweight shape {:?} does not hold {} words", p.qweight_shape, p.qweight.len())));
    }
    // Groups along the input, and the scale/zero of (group, out).
    let groups = match quant.group_size {
        Some(g) if inputs % g == 0 => inputs / g,
        Some(g) => return Err(bad(format!("{inputs} inputs do not divide into groups of {g}"))),
        None => 1,
    };
    let (scale_at, zero_at): (Box<dyn Fn(usize, usize) -> f32>, Box<dyn Fn(usize, usize) -> Result<f32, String>>) = match quant.kind {
        Kind::Compressed => {
            // scales [out, groups] (or one for the tensor); zeros likewise, unpacked.
            let one = p.scales.len() == 1;
            if !one && p.scales_shape != [outputs, groups] {
                return Err(bad(format!("weight_scale shape {:?} is not [{outputs}, {groups}]", p.scales_shape)));
            }
            let zeros = match p.qzeros {
                Some((z, shape)) if shape == [outputs, groups] && z.len() == outputs * groups => Some(z),
                Some((_, shape)) => return Err(bad(format!("weight_zero_point shape {shape:?} is not [{outputs}, {groups}]"))),
                None if quant.symmetric => None,
                None => return Err(bad("no weight_zero_point, and the config is not symmetric".into())),
            };
            (Box::new(move |g, j| if one { p.scales[0] } else { p.scales[j * groups + g] }), Box::new(move |g, j| Ok(zeros.map_or(sym_zero, |z| z[j * groups + g] as f32))))
        }
        _ => {
            if p.scales_shape != [groups, outputs] {
                return Err(bad(format!("scales shape {:?} is not [{groups}, {outputs}]", p.scales_shape)));
            }
            // qzeros packs the outputs; GPTQ stores zero-1, AWQ the zero.
            let zeros: Option<Vec<f32>> = match p.qzeros {
                Some((z, shape)) => {
                    let cols = outputs.div_ceil(pack);
                    if shape != [groups, cols] {
                        return Err(bad(format!("qzeros shape {shape:?} is not [{groups}, {cols}]")));
                    }
                    let plus = i64::from(quant.kind == Kind::Gptq);
                    Some((0..groups * outputs).map(|n| (unpack(z[(n / outputs) * cols + slot(quant, n % outputs, pack).0], slot(quant, n % outputs, pack).1, quant.bits, mask) + plus) as f32).collect())
                }
                None if quant.symmetric => None,
                None => return Err(bad("no qzeros, and the config is not symmetric".into())),
            };
            (Box::new(move |g, j| p.scales[g * outputs + j]), Box::new(move |g, j| Ok(zeros.as_ref().map_or(sym_zero, |z| z[g * outputs + j]))))
        }
    };
    if let Some(g) = p.g_idx {
        if quant.kind != Kind::Gptq {
            return Err(bad("g_idx beside a layout that has none".into()));
        }
        if g.len() != inputs || g.iter().any(|&v| v < 0 || v as usize >= groups) {
            return Err(bad(format!("g_idx of {} rows does not name {groups} groups for {inputs} inputs", g.len())));
        }
    }
    let group_of = |i: usize| p.g_idx.map_or_else(|| quant.group_size.map_or(0, |g| i / g), |g| g[i] as usize);
    let mut out = vec![0.0f32; outputs * inputs];
    for j in 0..outputs {
        for i in 0..inputs {
            let word = match quant.kind {
                Kind::Gptq => p.qweight[(i / pack) * outputs + j],
                Kind::Awq => p.qweight[i * (outputs / pack) + slot(quant, j, pack).0],
                Kind::Compressed => p.qweight[j * (inputs / pack) + i / pack],
            };
            let shift = match quant.kind {
                Kind::Awq => slot(quant, j, pack).1,
                _ => (i % pack) as u32 * quant.bits,
            };
            let g = group_of(i);
            out[j * inputs + i] = (unpack(word, shift, quant.bits, mask) as f32 - zero_at(g, j)?) * scale_at(g, j);
        }
    }
    Ok((out, [outputs, inputs]))
}

/// Where output `j` sits in its packed word: (word column, bit shift). AWQ's
/// GEMM layout interleaves the nibbles `[0,2,4,6,1,3,5,7]`; the others are
/// in order.
fn slot(quant: &Quant, j: usize, pack: usize) -> (usize, u32) {
    let within = j % pack;
    let nibble = if quant.kind == Kind::Awq { [0, 2, 4, 6, 1, 3, 5, 7][within] } else { within };
    (j / pack, nibble as u32 * quant.bits)
}

fn unpack(word: i32, shift: u32, _bits: u32, mask: i64) -> i64 {
    (i64::from(word) >> shift) & mask
}

#[cfg(test)]
mod tests {
    use super::*;

    fn quant(kind: Kind, bits: u32, group_size: Option<usize>, symmetric: bool) -> Quant {
        Quant { kind, bits, group_size, symmetric }
    }

    #[test]
    fn gptq_unpacks_along_the_input_and_adds_the_stored_zero_back() {
        // in=8 (one packed row), out=2, groups of 4. Column 0 values 0..8,
        // column 1 all 9. Stored zeros 7 and 0 stand for 8 and 1.
        let col0: i32 = (0..8).map(|v| v << (4 * v)).sum();
        let col1: i32 = (0..8).map(|v| 9 << (4 * v)).sum();
        let p = Packed { qweight: &[col0, col1], qweight_shape: [1, 2], qzeros: Some((&[0x07, 0x70], [2, 1])), scales: &[0.5, 2.0, 0.25, 1.0], scales_shape: [2, 2], g_idx: None };
        let (w, shape) = dequantize(&quant(Kind::Gptq, 4, Some(4), false), "x.qweight", &p).unwrap();
        assert_eq!(shape, [2, 8]);
        // out 0: (v-8)*0.5 for v in 0..4, then (v-8)*0.25 — wait, qzeros row
        // g packs both outputs: g0 word 0x07 = zeros (8, 1) stored (7, 0);
        // g1 word 0x70 = stored (0, 7), zeros (1, 8).
        assert_eq!(&w[..8], &[-4.0, -3.5, -3.0, -2.5, 0.75, 1.0, 1.25, 1.5]);
        // out 1: (9-1)*2 then (9-8)*1.
        assert_eq!(&w[8..], &[16.0, 16.0, 16.0, 16.0, 1.0, 1.0, 1.0, 1.0]);
    }

    #[test]
    fn gptq_g_idx_names_each_rows_group() {
        // in=8, out=8 (qzeros packs all 8), one group of 8 by width, but
        // g_idx puts the first row in group 1 of two.
        let qweight: Vec<i32> = (0..8).map(|j| if j == 0 { 0x8888_8889u32 as i32 } else { 0x8888_8888u32 as i32 }).collect();
        let scales: Vec<f32> = [1.0; 8].into_iter().chain([10.0; 8]).collect();
        let p = Packed { qweight: &qweight, qweight_shape: [1, 8], qzeros: Some((&[0x7777_7777, 0x7777_7777], [2, 1])), scales: &scales, scales_shape: [2, 8], g_idx: Some(&[1, 0, 0, 0, 0, 0, 0, 0]) };
        let (w, _) = dequantize(&quant(Kind::Gptq, 4, Some(4), false), "x.qweight", &p).unwrap();
        // out 0, in 0: value 9, zero 8, group 1 scale 10. The rest are 8-8.
        assert_eq!(w[0], 10.0);
        assert!(w[1..].iter().all(|v| *v == 0.0));
    }

    #[test]
    fn gptq_8bit_symmetric_needs_no_qzeros() {
        // in=4 packed in one word per output, out=1: values 128, 129, 0, 255.
        let word = 128 | (129 << 8) | (255 << 24);
        let p = Packed { qweight: &[word], qweight_shape: [1, 1], qzeros: None, scales: &[0.5], scales_shape: [1, 1], g_idx: None };
        let (w, shape) = dequantize(&quant(Kind::Gptq, 8, None, true), "x.qweight", &p).unwrap();
        assert_eq!(shape, [1, 4]);
        assert_eq!(w, [0.0, 0.5, -64.0, 63.5]);
    }

    #[test]
    fn awq_unpacks_along_the_output_in_its_interleaved_order() {
        // in=1, out=8: output j holds value j, packed at nibble
        // [0,2,4,6,1,3,5,7][j]. Zero 0, scale 1: the row reads back 0..8.
        let mut word = 0i32;
        for (j, nibble) in [0, 2, 4, 6, 1, 3, 5, 7].iter().enumerate() {
            word |= (j as i32) << (4 * nibble);
        }
        let p = Packed { qweight: &[word], qweight_shape: [1, 1], qzeros: Some((&[0], [1, 1])), scales: &[1.0; 8], scales_shape: [1, 8], g_idx: None };
        let (w, shape) = dequantize(&quant(Kind::Awq, 4, None, false), "x.qweight", &p).unwrap();
        assert_eq!(shape, [8, 1]);
        assert_eq!(w, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
    }

    #[test]
    fn compressed_pack_quantized_reads_rows_of_packed_inputs() {
        // out=2, in=8, groups of 4. Row 0 values 8..16, row 1 all 8.
        // Zero points unpacked [8, 4] per row; scales [0.5, 0.25] / [2, 1].
        let row0: i32 = (0..8).map(|v| (8 + v) << (4 * v)).sum();
        let row1: i32 = (0..8).map(|v| 8 << (4 * v)).sum();
        let p = Packed { qweight: &[row0, row1], qweight_shape: [2, 1], qzeros: Some((&[8, 4, 8, 4], [2, 2])), scales: &[0.5, 0.25, 2.0, 1.0], scales_shape: [2, 2], g_idx: None };
        let (w, shape) = dequantize(&quant(Kind::Compressed, 4, Some(4), false), "x.weight_packed", &p).unwrap();
        assert_eq!(shape, [2, 8]);
        assert_eq!(&w[..8], &[0.0, 0.5, 1.0, 1.5, 2.0, 2.25, 2.5, 2.75]);
        assert_eq!(&w[8..], &[0.0, 0.0, 0.0, 0.0, 4.0, 4.0, 4.0, 4.0]);
    }

    #[test]
    fn variants_no_reader_takes_are_refused_by_name() {
        let parse = |s: &str| super::parse(&serde_json::from_str(s).unwrap(), None).unwrap_err();
        assert!(parse(r#"{"quant_method":"gptq","checkpoint_format":"marlin_24"}"#).contains("marlin_24"));
        assert!(parse(r#"{"quant_method":"awq","version":"GEMV"}"#).contains("GEMV"));
        assert!(parse(r#"{"quant_method":"fp8"}"#).contains("fp8"));
        assert!(parse(r#"{"quant_method":"compressed-tensors","format":"float-quantized"}"#).contains("float-quantized"));
        assert!(parse(r#"{"quant_method":"gptq","bits":3}"#).contains("3 bits"));
    }

    #[test]
    fn shapes_that_do_not_describe_one_matrix_are_refused() {
        // scales for 3 outputs beside a qweight of 2.
        let p = Packed { qweight: &[0, 0], qweight_shape: [1, 2], qzeros: Some((&[0], [1, 1])), scales: &[1.0; 3], scales_shape: [1, 3], g_idx: None };
        assert!(dequantize(&quant(Kind::Gptq, 4, None, false), "x.qweight", &p).unwrap_err().contains("scales shape"));
        // No qzeros and not symmetric. AWQ packs the outputs into each word, so
        // one [1, 1] qweight is one input beside eight outputs: the scales have
        // to describe that matrix already, or their shape is refused first.
        let p = Packed { qweight: &[0], qweight_shape: [1, 1], qzeros: None, scales: &[1.0; 8], scales_shape: [1, 8], g_idx: None };
        assert!(dequantize(&quant(Kind::Awq, 4, None, false), "x.qweight", &p).unwrap_err().contains("no qzeros"));
    }
}
