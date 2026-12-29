//! Files whose experts lie end to end, against the same experts in padded
//! banks: made here from any such file ([`end_to_end`]), so that no converter
//! has a say in what is right.

use burn::tensor::Tensor;

use super::features::{FeedForward, SharedExpert};
use super::toys::{Toy, write};
use super::{Options, onboard_gguf};
use crate::gguf::tests::TestGguf;
use crate::gguf::{GgmlType, GgufFile, GgufValue};
use crate::models::CausalLm as _;

const KEY: &str = "expert_feed_forward_lengths";
const SHARED: &str = "expert_shared_feed_forward_length";

fn values(t: Tensor<2>) -> Vec<f32> {
    t.into_data().convert::<f32>().try_into_vec::<f32>().unwrap()
}

const fn id(t: GgmlType) -> u32 {
    let mut i = 0;
    loop {
        if let Some(o) = GgmlType::from_id(i)
            && o as u32 == t as u32
        {
            return i;
        }
        i += 1;
    }
}

/// 32 values as a scale on whole numbers of 4 or 5 bits.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn small_block(b: &[f32], to: GgmlType) -> Vec<u8> {
    let half = if to == GgmlType::Q40 { 8.0 } else { 16.0 };
    let scale = half::f16::from_f32(b.iter().fold(0f32, |m, v| m.max(v.abs())) / (half - 1.0));
    let by = if scale.to_f32() > 0.0 { 1.0 / scale.to_f32() } else { 0.0 };
    let q: Vec<u8> = b.iter().map(|v| ((v * by).round() + half).clamp(0.0, 2.0 * half - 1.0) as u8).collect();
    let mut out = scale.to_le_bytes().to_vec();
    if to == GgmlType::Q50 {
        // The fifth bits, then the lower four.
        out.extend(q.iter().enumerate().fold(0u32, |m, (i, q)| m | u32::from(q >> 4) << i).to_le_bytes());
    }
    out.extend((0..16).map(|i| q[i] & 15 | (q[i + 16] & 15) << 4));
    out
}

/// `v` stored as `to`: f32, f16, bf16, `Q8_0`, `Q4_0` or `Q5_0`.
fn stored_as(v: &[f32], to: GgmlType) -> Vec<u8> {
    use rayon::prelude::*;
    match to {
        GgmlType::F32 => v.iter().flat_map(|v| v.to_le_bytes()).collect(),
        GgmlType::F16 => v.iter().flat_map(|v| half::f16::from_f32(*v).to_le_bytes()).collect(),
        GgmlType::BF16 => v.iter().flat_map(|v| half::bf16::from_f32(*v).to_le_bytes()).collect(),
        GgmlType::Q80 => v
            .par_chunks_exact(32)
            .flat_map_iter(|b| {
                let scale = b.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.0;
                let by = if scale > 0.0 { 1.0 / scale } else { 0.0 };
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                half::f16::from_f32(scale).to_le_bytes().into_iter().chain(b.iter().map(move |v| (v * by).round() as i8 as u8)).collect::<Vec<u8>>()
            })
            .collect(),
        GgmlType::Q40 | GgmlType::Q50 => v.par_chunks_exact(32).flat_map_iter(|b| small_block(b, to)).collect(),
        _ => panic!("no way to write {to:?} here"),
    }
}

/// The widths the header of `f` gives, a list a layer.
fn widths_of(f: &GgufFile) -> Vec<Vec<usize>> {
    let key = |k: &str| f.get(&format!("{}.{k}", f.architecture().unwrap())).unwrap();
    let n = usize::try_from(key("expert_count").as_u64().unwrap()).unwrap();
    let all: Vec<usize> = key(KEY).as_array().unwrap().iter().map(|v| usize::try_from(v.as_i64().unwrap()).unwrap()).collect();
    all.chunks(n).map(<[usize]>::to_vec).collect()
}

/// `f`, whose experts lie in banks padded to the widest, with its experts end
/// to end: gate and up stored as `rows`, down as `down`. All else is copied.
fn end_to_end(f: &GgufFile, rows: GgmlType, down: GgmlType) -> Vec<u8> {
    end_to_end_by(f, rows, &|_| down)
}

/// [`end_to_end`] with a type of down for each layer.
fn end_to_end_by(f: &GgufFile, rows: GgmlType, downs: &dyn Fn(usize) -> GgmlType) -> Vec<u8> {
    let widths = widths_of(f);
    let mut header = f.metadata.iter().filter(|(k, _)| !k.ends_with(SHARED)).fold(TestGguf::new(), |h, (k, v)| h.kv_value(k, v));
    // The part every token runs has a width in each layer.
    let shared = |l: usize| f.tensors.iter().find(|t| t.name == format!("blk.{l}.ffn_up_shexp.weight")).map_or(0, |t| i32::try_from(t.dims[1]).unwrap());
    header = header.kv_i32_array(&format!("{}.{SHARED}", f.architecture().unwrap()), &(0..widths.len()).map(shared).collect::<Vec<_>>());
    let mut payload: Vec<u8> = Vec::new();
    for t in &f.tensors {
        payload.resize(payload.len().next_multiple_of(32), 0);
        let at = payload.len() as u64;
        let layer = t.name.strip_prefix("blk.").and_then(|n| n.split_once('.')).and_then(|(l, _)| l.parse::<usize>().ok());
        let is_down = t.name.contains(".ffn_down_");
        let part = if t.name.ends_with("_exps.weight") { Some(false) } else if t.name.ends_with("shexp.weight") && !t.name.contains("gate_inp") { Some(true) } else { None };
        let Some(shared) = part else {
            header = header.tensor(&t.name, &t.dims, id(t.dtype), at);
            payload.extend(f.read_tensor_raw(&t.name).unwrap());
            continue;
        };
        let v = f.read_tensor_f32(&t.name).unwrap();
        let size = |i: usize| usize::try_from(t.dims[i]).unwrap();
        let (inp, out) = (size(0), size(1));
        // Every expert's own part of its bank, one after another.
        let own = if shared { vec![if is_down { inp } else { out }] } else { widths[layer.unwrap()].clone() };
        let bank = |e: usize| &v[e * inp * out..(e + 1) * inp * out];
        let (dims, v, to) = if is_down {
            let down = downs(layer.unwrap());
            let block = usize::try_from(down.block_size()).unwrap();
            let wide: usize = own.iter().map(|w| w.next_multiple_of(block)).sum();
            let mut all = Vec::with_capacity(wide * out);
            for o in 0..out {
                for (e, &w) in own.iter().enumerate() {
                    all.extend_from_slice(&bank(e)[o * inp..o * inp + w]);
                    all.resize(all.len() + w.next_multiple_of(block) - w, 0.0);
                }
            }
            ([wide as u64, out as u64], all, down)
        } else {
            let all: Vec<f32> = own.iter().enumerate().flat_map(|(e, &w)| bank(e)[..w * inp].iter().copied()).collect();
            ([inp as u64, own.iter().sum::<usize>() as u64], all, rows)
        };
        header = header.tensor(&t.name, &dims, id(to), at);
        payload.extend(stored_as(&v, to));
    }
    header.build_with_payload(&payload)
}

/// Widths no block has, of a toy's four experts 64 wide at most.
const WIDTHS: [[i32; 4]; 4] = [[40, 64, 7, 33], [1, 64, 0, 50], [64, 64, 64, 64], [3, 5, 64, 31]];

/// A toy with an always-on part of 44 units and `top_k` of four experts, one
/// choice for all of its layers, written with padded banks.
fn padded(top_k: usize) -> super::toys::Written {
    toy(top_k, None, &|_, _| {})
}

/// [`padded`], its tensors through `change`; `only`: what the header says of
/// its router only choosing, if anything.
fn toy(top_k: usize, only: Option<bool>, change: &dyn Fn(&str, &mut [f32])) -> super::toys::Written {
    let mut t = Toy::converted();
    for l in &mut t.x.layers {
        if let FeedForward::Routed { top_k: k, shared, width, experts, .. } = &mut l.ffn {
            assert_eq!(*experts, 4);
            *width = 64;
            *k = top_k;
            *shared = Some(SharedExpert { width: 44, count: 1, gated: false });
        }
    }
    let made = t.weights(&crate::backend::cpu_device());
    let tensors: Vec<_> = t
        .x
        .tensors()
        .into_iter()
        .map(|w| {
            let (dims, mut v) = made.stored(&w.name).unwrap();
            if let Some((l, field)) = w.name.strip_prefix("blk.").and_then(|n| n.split_once('.')).filter(|(_, f)| f.ends_with("_exps.weight")) {
                let widths = WIDTHS[l.parse::<usize>().unwrap()];
                let (inp, out) = (dims[0] as usize, dims[1] as usize);
                for (i, v) in v.iter_mut().enumerate() {
                    let unit = if field.starts_with("ffn_down") { i % inp } else { i / inp % out };
                    if unit >= widths[i / (inp * out)] as usize {
                        *v = 0.0;
                    }
                }
            }
            change(&w.name, &mut v);
            (w.name, dims, v)
        })
        .collect();
    let all: Vec<i32> = WIDTHS[..t.x.layers.len()].iter().flatten().copied().collect();
    let mut header = t.header().kv_i32_array(&format!("{}.{KEY}", t.arch), &all);
    if let Some(only) = only {
        header = header.kv_value(&format!("{}.expert_selection_only", t.arch), &GgufValue::Bool(only));
    }
    write(header, tensors, false)
}

/// A file of these bytes beside `of`.
fn beside(of: &std::path::Path, name: &str, bytes: &[u8]) -> std::path::PathBuf {
    let p = of.with_file_name(name);
    std::fs::write(&p, bytes).unwrap();
    p
}

/// Eight tokens as a prompt, then two more, on `d`.
fn answers(g: &super::Graph, d: &burn::tensor::Device) -> Vec<f32> {
    let _all = crate::models::AllRows::enter();
    let mut c = g.new_cache();
    let mut out = values(g.forward(&[3, 17, 5, 9, 40, 2, 11, 28], 0, &mut c, d));
    for (i, id) in [33u32, 8].into_iter().enumerate() {
        out.extend(values(g.forward(&[id], 8 + i, &mut c, d)));
    }
    out
}

fn worst(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let peak = b.iter().fold(0f32, |m, v| m.max(v.abs()));
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max) / peak
}

const MIXES: [(GgmlType, GgmlType); 7] = [(GgmlType::BF16, GgmlType::BF16), (GgmlType::BF16, GgmlType::Q80), (GgmlType::F32, GgmlType::F32), (GgmlType::F16, GgmlType::F16), (GgmlType::Q80, GgmlType::Q80), (GgmlType::Q80, GgmlType::F16), (GgmlType::F32, GgmlType::Q80)];

/// Experts end to end are the padded ones, in every mix of types a toy can be
/// written in, all on or two of four, with a choice shared by a block of
/// layers and an always-on part whose width is no whole block.
#[test]
fn experts_end_to_end_are_the_padded_ones() {
    let host = crate::backend::cpu_device();
    for top_k in [4, 2] {
        let old = padded(top_k);
        let f = GgufFile::open(&old).unwrap();
        let want = answers(&onboard_gguf(&old, &host, Options::default()).unwrap().graph, &host);
        for (rows, down) in MIXES {
            let new = beside(&old, "packed.gguf", &end_to_end(&f, rows, down));
            let g = onboard_gguf(&new, &host, Options::default()).unwrap().graph;
            let pool = super::moe::pool(&g).unwrap();
            for (l, widths) in WIDTHS.iter().enumerate().take(pool.num_layers()) {
                for (e, &w) in widths.iter().enumerate() {
                    let home = pool.home(l, e);
                    let (row, at) = home.packed().expect("a view of its layer's units");
                    assert_eq!((at, row.units(&(e..e + 1)).len()), (e, w as usize));
                }
            }
            let limit = if matches!((rows, down), (GgmlType::F32, GgmlType::F32)) { 1e-4 } else if down == GgmlType::F16 && rows == GgmlType::F16 { 1e-3 } else { 2e-2 };
            let apart = worst(&answers(&g, &host), &want);
            // Its values alone, whatever they were stored as.
            let exact = crate::import::with_float_load(|| onboard_gguf(&new, &host, Options::default())).unwrap().graph;
            assert!(worst(&answers(&exact, &host), &want) < limit, "{rows:?} and {down:?} as floats");
            println!("{rows:?} and {down:?}, {top_k} of 4 on: apart by {apart:.1e}");
            assert!(apart < limit, "{rows:?} and {down:?}, {top_k} on: {apart}");
        }
    }
}

const ROUTER: &str = "ffn_gate_inp.weight";

/// `expert_selection_only`: the router chooses and no more. With every expert
/// on it has no say at all, the layer is the plain sum of its parts; with some
/// off it still says which.
#[test]
fn a_router_that_only_chooses_adds_each_expert_whole() {
    let host = crate::backend::cpu_device();
    let run = |top_k, only, change: &dyn Fn(&str, &mut [f32])| {
        let old = toy(top_k, only, change);
        let new = beside(&old, "packed.gguf", &end_to_end(&GgufFile::open(&old).unwrap(), GgmlType::F32, GgmlType::F32));
        [&*old, new.as_path()].map(|p| answers(&onboard_gguf(p, &host, Options::default()).unwrap().graph, &host))
    };
    let backward = |n: &str, v: &mut [f32]| if n.ends_with(ROUTER) { v.reverse() };
    // Scores that are all a quarter, of parts four times as large.
    let even = |n: &str, v: &mut [f32]| v.iter_mut().for_each(|v| if n.ends_with(ROUTER) { *v *= 1e-7 } else if n.ends_with("ffn_down_exps.weight") { *v *= 4.0 });
    let [want, _] = run(4, None, &even);
    for got in run(4, Some(true), &|_, _| {}).into_iter().chain(run(4, Some(true), &backward)) {
        assert!(worst(&got, &want) < 1e-4, "{}", worst(&got, &want));
    }
    let [weighed, _] = run(4, None, &|_, _| {});
    let [said, _] = run(4, Some(false), &|_, _| {});
    assert!(worst(&said, &weighed) < 1e-6, "silent, a softmax weighs");
    assert!(worst(&weighed, &want) > 1e-3, "weights change the answers: {}", worst(&weighed, &want));
    let [[a, b], [c, _]] = [run(2, Some(true), &|_, _| {}), run(2, Some(true), &backward)];
    assert!(worst(&a, &b) < 1e-4, "both layouts choose alike");
    assert!(worst(&a, &c) > 1e-3 && worst(&a, &want) > 1e-3, "two of four are the router's");
    // One that cannot choose is refused as ever.
    let alike = toy(4, Some(true), &|n, v| if n.ends_with(ROUTER) { v.fill(0.0) });
    let e = onboard_gguf(&alike, &host, Options::default()).err().expect("refused");
    assert!(e.contains("scores every expert alike"), "{e}");
    // Nor can the weights sum to one as well.
    let chosen = toy(4, Some(true), &|_, _| {});
    let f = GgufFile::open(&chosen).unwrap();
    let tensors: Vec<_> = f.tensors.iter().map(|t| (t.name.clone(), t.dims.clone(), f.read_tensor_f32(&t.name).unwrap())).collect();
    let header = f.metadata.iter().filter(|(k, _)| !k.ends_with("expert_weights_norm")).fold(TestGguf::new(), |h, (k, v)| h.kv_value(k, v));
    let both = write(header.kv_value(&format!("{}.expert_weights_norm", f.architecture().unwrap()), &GgufValue::Bool(true)), tensors, false);
    let e = onboard_gguf(&both, &host, Options::default()).err().expect("refused");
    assert!(e.contains("expert_selection_only") && e.contains("expert_weights_norm"), "{e}");
}

/// The same on a card: every expert there, or every other one.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a CUDA device"]
fn gpu_experts_end_to_end_are_the_padded_ones() {
    use super::rehome;
    let (host, gpu) = (crate::backend::cpu_device(), crate::backend::cuda_device());
    for (top_k, only) in [(4, None), (2, None), (4, Some(true)), (2, Some(true))] {
        let old = toy(top_k, only, &|_, _| {});
        let f = GgufFile::open(&old).unwrap();
        let want = answers(&onboard_gguf(&old, &host, Options::default()).unwrap().graph, &host);
        for (rows, down) in MIXES {
            let new = beside(&old, "packed.gguf", &end_to_end(&f, rows, down));
            let mut g = onboard_gguf(&new, &host, Options::default()).unwrap().graph;
            let mut copies = rehome::Copies::default();
            // What a part left at home also keeps its blocks there listed.
            let _away: Vec<_> = rehome::parts(&g).iter().map(|p| rehome::send(&mut g, p, &gpu, &mut copies).unwrap()).collect();
            let pool = super::moe::pool(&g).unwrap();
            for step in [1, 2] {
                for l in 0..pool.num_layers() {
                    let on: Vec<u16> = (0..4).step_by(step).collect();
                    pool.set_resident(l, &on, &gpu).unwrap();
                }
                for on_card in [true, false] {
                    pool.set_device_routed(on_card);
                    let apart = worst(&answers(&g, &gpu), &want);
                    println!("{rows:?} and {down:?}, {top_k} of 4 on, every {step}. there, chosen there {on_card}: apart by {apart:.1e}");
                    assert!(apart < 2e-2, "{rows:?} and {down:?}, {top_k} on, every {step}. there: {apart}");
                }
            }
        }
    }
}

/// A header and tensors that do not agree are refused, and the file named.
#[test]
fn malformed_experts_end_to_end_are_refused() {
    let host = crate::backend::cpu_device();
    let old = padded(4);
    let good = beside(&old, "good.gguf", &end_to_end(&GgufFile::open(&old).unwrap(), GgmlType::Q80, GgmlType::Q80));
    let f = GgufFile::open(&good).unwrap();
    // The file again, a key's value or a tensor's shape and type changed.
    type Dims = (Vec<u64>, u32);
    let again = |key: &dyn Fn(&str, &GgufValue) -> Option<GgufValue>, tensor: &dyn Fn(&str, Dims) -> Dims| {
        let mut h = f.metadata.iter().filter_map(|(k, v)| Some((k, key(k, v)?))).fold(TestGguf::new(), |h, (k, v)| h.kv_value(k, &v));
        let mut payload = Vec::new();
        for t in &f.tensors {
            payload.resize(payload.len().next_multiple_of(32), 0);
            let (dims, ty) = tensor(&t.name, (t.dims.clone(), id(t.dtype)));
            h = h.tensor(&t.name, &dims, ty, payload.len() as u64);
            let mut raw = f.read_tensor_raw(&t.name).unwrap();
            if ty != id(t.dtype) || dims != t.dims {
                raw.resize(raw.len() * 2, 0);
            }
            payload.extend(raw);
        }
        beside(&old, "bad.gguf", &h.build_with_payload(&payload))
    };
    let same_key = |_: &str, v: &GgufValue| Some(v.clone());
    let same = |_: &str, d: Dims| d;
    let refused = |p: &std::path::Path, says: &[&str]| {
        let e = onboard_gguf(p, &host, Options::default()).err().expect("refused");
        assert!(e.contains("bad.gguf"), "names the file: {e}");
        says.iter().for_each(|s| assert!(e.contains(s), "{s}: {e}"));
    };
    let is = |k: &str| k.ends_with(KEY);
    assert!(onboard_gguf(&again(&same_key, &same), &host, Options::default()).is_ok(), "unchanged it loads");
    refused(&again(&|k, v| (!is(k)).then(|| v.clone()), &same), &[KEY, "blk.0"]);
    let list = |change: &dyn Fn(&mut Vec<GgufValue>), k: &str, v: &GgufValue| {
        let mut all = if is(k) { v.as_array().unwrap().to_vec() } else { return Some(v.clone()) };
        change(&mut all);
        Some(GgufValue::Array(all))
    };
    refused(&again(&|k, v| list(&|a| a[1] = a[0].clone(), k, v), &same), &[KEY, "blk.0"]);
    refused(&again(&|k, v| list(&|a| drop(a.pop()), k, v), &same), &[KEY]);
    // So is the width of what every token runs, one for all layers or each its own.
    let shared = |to: GgufValue| again(&move |k, v| Some(if k.ends_with(SHARED) { to.clone() } else { v.clone() }), &same);
    assert!(onboard_gguf(&shared(GgufValue::U32(44)), &host, Options::default()).is_ok());
    refused(&shared(GgufValue::U32(64)), &[SHARED, "blk.0"]);
    refused(&shared(GgufValue::Array([44, 45, 44, 44].map(GgufValue::I32).to_vec())), &[SHARED, "blk.1"]);
    // Two widths changed places between blocks: as many units, other columns.
    let widths = |k: &str, v: &GgufValue| list(&|a| { a[0] = GgufValue::I32(33); a[3] = GgufValue::I32(40); a[1] = GgufValue::I32(63); a[2] = GgufValue::I32(8); }, k, v);
    assert!(onboard_gguf(&again(&widths, &same), &host, Options::default()).is_ok(), "the same columns, which only the values could tell");
    let widths = |k: &str, v: &GgufValue| list(&|a| { a[0] = GgufValue::I32(65); a[1] = GgufValue::I32(39); }, k, v);
    refused(&again(&widths, &same), &["blk.0.ffn_down_exps.weight"]);
    refused(&again(&same_key, &|n, (d, t)| if n == "blk.1.ffn_down_exps.weight" { (vec![d[0] + 32, d[1]], t) } else { (d, t) }), &["blk.1.ffn_down_exps.weight"]);
    refused(&again(&same_key, &|n, (d, t)| if n == "blk.0.ffn_down_shexp.weight" { (vec![d[0] + 32, d[1]], t) } else { (d, t) }), &["blk.0.ffn_down_shexp.weight"]);
    // A type no kernel multiplies.
    refused(&again(&same_key, &|n, (d, t)| if n == "blk.0.ffn_up_exps.weight" { (d, id(GgmlType::Q41)) } else { (d, t) }), &["blk.0.ffn_up_exps.weight", "Q4_1"]);
    // And no pack is made of it.
    let dir = old.with_file_name("pack");
    let e = crate::pack::import_gguf(&good, &dir, &crate::pack::Precision::ALL, &|t| crate::disk::import_action(t, 4), |_, _, _| {}).expect_err("refused");
    assert!(e.contains("good.gguf") && e.contains("end to end") && !dir.exists(), "{e}");
}

/// The stored blocks reach the kernels as the file has them: views of its
/// map, in any type.
#[test]
fn a_matrix_end_to_end_is_a_view_of_the_file() {
    use crate::nn::kquant::Kind;
    use crate::nn::kquant::tests::blocks;
    use crate::nn::packed::Mat;
    const N: usize = 256;
    for (ty, bytes) in [
        (GgmlType::Q4K, blocks(Kind::Q4K, 9, N)),
        (GgmlType::Q6K, blocks(Kind::Q6K, 9, N)),
        (GgmlType::Q80, blocks(Kind::Q80, 9, N)),
        (GgmlType::F16, (0..9 * N * 2).map(|i| (i % 60) as u8).collect()),
        (GgmlType::F32, (0..9 * N * 4).map(|i| (i % 60) as u8).collect()),
    ] {
        let raw = TestGguf::new().kv_str("general.architecture", "test").tensor("m.weight", &[N as u64, 9], id(ty), 0).build_with_payload(&bytes);
        let dir = std::env::temp_dir().join(format!("mummu-view-{}-{ty:?}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("m.gguf");
        std::fs::write(&p, raw).unwrap();
        let f = GgufFile::open(&p).unwrap();
        let m = super::bank::mat(&f, &f.tensors[0]).unwrap();
        assert_eq!((m.out(), m.inp(), m.bytes()), (9, N, bytes.len()), "{ty:?}");
        assert!(m.mapped() && m.rows(&(2..5)).mapped() && m.cols(&(0..N)).mapped(), "{ty:?}");
        assert_eq!(m.gathered(), bytes, "{ty:?}");
        assert_eq!(matches!(m, Mat::Blocks(_)), ty.block_size() > 1);
        drop(f);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// `Q4_0` and `Q5_0` answer as the same values in `Q8_0`, to the bit: they
/// are read as that, once, and what cuts them into experts copies nothing.
/// Blocks of a flat type as `Q8_0` ones: the same scales and whole numbers.
fn as_q8(ty: GgmlType, raw: &[u8]) -> Vec<u8> {
    let kind = crate::nn::kquant::Kind::of(ty).unwrap();
    raw.chunks_exact(kind.block_bytes()).flat_map(|b| {
        let one = [&[0x00, 0x3C], &b[2..]].concat();
        let whole = crate::gguf::dequantize(ty, &one).unwrap();
        b[..2].iter().copied().chain(whole.into_iter().map(|v| v as i8 as u8)).collect::<Vec<_>>()
    }).collect()
}

fn small_types(on: &dyn Fn(&std::path::Path) -> Vec<f32>) {
    let old = padded(4);
    let small = |ty| beside(&old, "small.gguf", &end_to_end(&GgufFile::open(&old).unwrap(), ty, ty));
    for ty in [GgmlType::Q40, GgmlType::Q50] {
        let p = small(ty);
        let got = on(&p);
        let f = GgufFile::open(&p).unwrap();
        let wide = |n: &str| f.tensors.iter().any(|t| t.name == n && t.dtype == ty);
        // Its blocks as Q8_0 ones, the file otherwise as it is.
        let header = f.metadata.iter().fold(TestGguf::new(), |h, (k, v)| h.kv_value(k, v));
        let (mut h, mut payload) = (header, Vec::new());
        for t in &f.tensors {
            payload.resize(payload.len().next_multiple_of(32), 0);
            let (ty, raw) = if wide(&t.name) { (GgmlType::Q80, as_q8(t.dtype, &f.tensor_blocks(&t.name).unwrap().unwrap())) } else { (t.dtype, f.read_tensor_raw(&t.name).unwrap()) };
            h = h.tensor(&t.name, &t.dims, id(ty), payload.len() as u64);
            payload.extend(raw);
        }
        let want = on(&beside(&old, "wide.gguf", &h.build_with_payload(&payload)));
        assert!(worst(&got, &want) < 1e-6, "{ty:?}: {}", worst(&got, &want));
        let down = f.tensors.iter().find(|t| t.name == "blk.0.ffn_down_exps.weight").unwrap();
        let m = super::bank::mat(&f, down).unwrap();
        assert_eq!(m.block(), 32);
        assert!(m.shares(&m.cols(&(32..64))) && m.shares(&m.rows(&(1..3))), "a window is no copy");
    }
}

#[test]
fn small_whole_numbers_answer_as_q8() {
    let host = crate::backend::cpu_device();
    small_types(&|p| answers(&onboard_gguf(p, &host, Options::default()).unwrap().graph, &host));
}

/// A file whose layers have down in different types, always-on part and
/// experts, answers as its values do in f32, by `on` too.
fn downs_of_every_type(on: &dyn Fn(&std::path::Path) -> Vec<f32>) {
    let host = crate::backend::cpu_device();
    let types = [GgmlType::Q80, GgmlType::Q50, GgmlType::F16, GgmlType::Q40, GgmlType::BF16];
    for top_k in [2, 4] {
        let old = padded(top_k);
        for first in 0..types.len() {
            let down = |l: usize| types[(first + l) % types.len()];
            let p = beside(&old, "mixed.gguf", &end_to_end_by(&GgufFile::open(&old).unwrap(), GgmlType::Q80, &down));
            let f = GgufFile::open(&p).unwrap();
            let kinds: std::collections::HashSet<String> = f.tensors.iter().filter(|t| t.name.contains(".ffn_down_")).map(|t| format!("{:?}", t.dtype)).collect();
            assert!(kinds.len() > 1, "{kinds:?}");
            let plain = crate::import::with_float_load(|| answers(&onboard_gguf(&p, &host, Options::default()).unwrap().graph, &host));
            let by = worst(&on(&p), &plain);
            assert!(by < 2e-2, "{top_k} on, {:?} first: {by}", types[first]);
        }
    }
}

#[test]
fn layers_may_have_down_in_types_of_their_own() {
    let host = crate::backend::cpu_device();
    downs_of_every_type(&|p| answers(&onboard_gguf(p, &host, Options::default()).unwrap().graph, &host));
}

/// Write `MUMMU_SPLIT_GGUF`, a real file with padded banks, again with its
/// experts end to end, as `MUMMU_SPLIT_OUT`: gate, up and down in `Q8_0`, or
/// in f16 with `MUMMU_SPLIT_F16`, which keeps its values as they are.
#[test]
#[ignore = "writes a real model's file"]
fn a_real_file_is_written_end_to_end() {
    let missing: Vec<&str> = ["MUMMU_SPLIT_GGUF", "MUMMU_SPLIT_OUT"].into_iter().filter(|k| std::env::var_os(k).is_none()).collect();
    if !missing.is_empty() {
        eprintln!("skipped: {} fixture var(s) unset: {}", missing.len(), missing.join(", "));
        return;
    }
    let (from, to) = ["MUMMU_SPLIT_GGUF", "MUMMU_SPLIT_OUT"].map(|k| std::path::PathBuf::from(std::env::var_os(k).expect(k))).into();
    assert!(from.is_file(), "MUMMU_SPLIT_GGUF is not a file: {}", from.display());
    let ty = if std::env::var_os("MUMMU_SPLIT_F16").is_some() { GgmlType::F16 } else { GgmlType::Q80 };
    let bytes = end_to_end(&GgufFile::open(&from).unwrap(), ty, ty);
    println!("{} bytes from {}", bytes.len(), std::fs::metadata(&from).unwrap().len());
    std::fs::write(&to, bytes).unwrap();
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a CUDA device"]
fn gpu_small_whole_numbers_answer_as_q8() {
    let (host, gpu) = (crate::backend::cpu_device(), crate::backend::cuda_device());
    small_types(&|p| on_card(p, &host, &gpu, &[0, 1, 2, 3]));
}

/// The model of `p` on `gpu` with `there` of each layer's experts, by its
/// answers.
#[cfg(feature = "cuda")]
fn on_card(p: &std::path::Path, host: &burn::tensor::Device, gpu: &burn::tensor::Device, there: &[u16]) -> Vec<f32> {
    let mut g = onboard_gguf(p, host, Options::default()).unwrap().graph;
    let mut copies = super::rehome::Copies::default();
    let _away: Vec<_> = super::rehome::parts(&g).iter().map(|p| super::rehome::send(&mut g, p, gpu, &mut copies).unwrap()).collect();
    let pool = super::moe::pool(&g).unwrap();
    (0..pool.num_layers()).for_each(|l| assert!(pool.set_resident(l, there, gpu).is_ok()));
    answers(&g, gpu)
}

/// All experts on the card, and half of them.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a CUDA device"]
fn gpu_layers_may_have_down_in_types_of_their_own() {
    let (host, gpu) = (crate::backend::cpu_device(), crate::backend::cuda_device());
    downs_of_every_type(&|p| on_card(p, &host, &gpu, &[0, 1, 2, 3]));
    downs_of_every_type(&|p| on_card(p, &host, &gpu, &[1, 3]));
}

/// How many experts run is a knob of a live model: with all of a router that
/// only chooses nothing chooses, with fewer the card does again, and a step
/// recorded before says neither. A prompt, single tokens, recorded ones; all
/// experts on the card, and half of them.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a CUDA device"]
fn gpu_a_live_layer_follows_how_many_experts_run() {
    use crate::capture::{StepMode, greedy_decode, replays};
    let (host, gpu) = (crate::backend::cpu_device(), crate::backend::cuda_device());
    let old = toy(4, Some(true), &|_, _| {});
    let file = beside(&old, "live.gguf", &end_to_end(&GgufFile::open(&old).unwrap(), GgmlType::Q80, GgmlType::Q80));
    // What the file's values say, at every setting.
    let exact = crate::import::with_float_load(|| onboard_gguf(&file, &host, Options::default())).unwrap().graph;
    let all = super::moe::pool(&exact).unwrap();
    let mut want = std::collections::BTreeMap::new();
    for cap in [0, 2, 3] {
        all.set_top_k_cap(cap);
        want.insert(cap, answers(&exact, &host));
    }
    assert!(worst(&want[&2], &want[&0]) > 1e-3 && worst(&want[&3], &want[&0]) > 1e-3, "the knob does something");
    let mut g = onboard_gguf(&file, &host, Options::default()).unwrap().graph;
    let mut copies = super::rehome::Copies::default();
    let _away: Vec<_> = super::rehome::parts(&g).iter().map(|p| super::rehome::send(&mut g, p, &gpu, &mut copies).unwrap()).collect();
    g.static_on().store(true, std::sync::atomic::Ordering::Relaxed);
    let pool = super::moe::pool(&g).unwrap();
    pool.set_device_routed(true);
    for there in [&[0u16, 1, 2, 3][..], &[1, 3]] {
        (0..pool.num_layers()).for_each(|l| assert!(pool.set_resident(l, there, &gpu).is_ok()));
        for cap in [0, 2, 0, 3, 2, 0] {
            pool.set_top_k_cap(cap);
            assert_eq!(g.experts_on(), Some((if cap == 0 { 4 } else { cap }, 4)));
            assert!(g.nodes.iter().filter_map(|n| n.block.routed()).all(|r| r.way().every(&r.pool) == (cap == 0)));
            let apart = worst(&answers(&g, &gpu), &want[&cap]);
            println!("{there:?} there, cap {cap}: apart by {apart:.1e}");
            assert!(apart < 1e-2, "{there:?} there, cap {cap}: {apart}");
            let from = replays();
            let [plain, recorded] = [StepMode::Dynamic, StepMode::Captured].map(|m| greedy_decode(&g, &[3, 17, 5, 9], 12, &gpu, m));
            assert_eq!(plain, recorded, "{there:?} there, cap {cap}");
            assert_eq!(replays() > from, there.len() == 4, "whole layers are recorded whole");
        }
    }
}
