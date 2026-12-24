//! What a routed layer's experts are given: the rows each one served and with
//! what weight, and the expert's own weights out of the file. For tools that
//! study experts (`mummu-bench`'s `expert-redundancy`); nothing is kept, and
//! nothing is computed, outside [`watching`]. And a dense layer's FFN done by
//! the tool in the model's place ([`replacing`]), to see what a change to it
//! does to the model's answers.

use std::cell::RefCell;
use std::collections::BTreeMap;

use burn::tensor::Tensor;

use super::ir::RoutedFfn;
use crate::gguf::GgufFile;

/// What reached one routed layer while it was watched.
#[derive(Debug, Clone, Default)]
pub struct LayerRows {
    pub width: usize,
    /// The layer's input rows, `[rows, width]`.
    pub x: Vec<f32>,
    /// For every expert the rows it served, and its weight in each.
    pub experts: Vec<Vec<(usize, f32)>>,
}

thread_local! {
    static SEEN: RefCell<Option<BTreeMap<usize, LayerRows>>> = const { RefCell::new(None) };
}

/// Run `f`, and return with its result what the routed `layers` were given by
/// the forwards `f` made on this thread. A layer no forward reached has no
/// rows. Not to be nested: the inner call would take the outer one's rows.
pub fn watching<T>(layers: &[usize], f: impl FnOnce() -> T) -> (T, BTreeMap<usize, LayerRows>) {
    /// Stops watching, on unwind too.
    struct Stop;
    impl Drop for Stop {
        fn drop(&mut self) {
            SEEN.with(|s| s.borrow_mut().take());
        }
    }
    SEEN.with(|s| *s.borrow_mut() = Some(layers.iter().map(|&l| (l, LayerRows::default())).collect()));
    let _stop = Stop;
    let out = f();
    (out, SEEN.with(|s| s.borrow_mut().take()).unwrap_or_default())
}

/// What does a dense layer's FFN: the layer, and its input `[rows, width]`.
type Instead = std::rc::Rc<dyn Fn(usize, &Tensor<2>) -> Option<Tensor<2>>>;

thread_local! {
    static INSTEAD: RefCell<Option<Instead>> = const { RefCell::new(None) };
}

/// Run `f` with `ffn` asked first for the output of every dense FFN in the
/// forwards `f` makes on this thread; where it has none the model's own runs.
/// For layers whole on one device, as on the CPU. Not to be nested.
pub fn replacing<T>(ffn: impl Fn(usize, &Tensor<2>) -> Option<Tensor<2>> + 'static, f: impl FnOnce() -> T) -> T {
    /// Gives the model its FFNs back, on unwind too.
    struct Stop;
    impl Drop for Stop {
        fn drop(&mut self) {
            INSTEAD.with(|s| s.borrow_mut().take());
        }
    }
    INSTEAD.with(|s| *s.borrow_mut() = Some(std::rc::Rc::new(ffn)));
    let _stop = Stop;
    f()
}

/// The output that [`replacing`] has for layer `layer`'s FFN.
pub(super) fn instead(layer: usize, xt: &Tensor<2>) -> Option<Tensor<2>> {
    let ffn = INSTEAD.with(|s| s.borrow().clone())?;
    ffn(layer, xt)
}

/// Keep `xt [rows, width]` and where `r` sends it, when its layer is watched.
/// The routing is worked out here as well: the forward may do it on a device.
pub(super) fn see(r: &RoutedFfn, xt: &Tensor<2>, top_k: usize) {
    if !SEEN.with(|s| s.borrow().as_ref().is_some_and(|m| m.contains_key(&r.layer))) {
        return;
    }
    let routing = crate::nn::route_by(&r.route, crate::nn::linear2(&r.router, xt.clone()), r.n_experts, top_k);
    let x = xt.clone().into_data().convert::<f32>().try_into_vec::<f32>().expect("a layer's input read back");
    SEEN.with(|s| {
        let mut s = s.borrow_mut();
        let Some(rows) = s.as_mut().and_then(|m| m.get_mut(&r.layer)) else { return };
        rows.width = xt.dims()[1];
        let before = rows.x.len() / rows.width;
        rows.x.extend(x);
        rows.experts.resize(r.n_experts, Vec::new());
        for (mine, (at, weights)) in rows.experts.iter_mut().zip(&routing.per_expert) {
            mine.extend(at.iter().zip(weights).map(|(&row, &w)| (before + usize::try_from(row).expect("a row"), w)));
        }
    });
}

/// One expert's `SwiGLU` weights as plain numbers, a row per neuron for `gate`
/// and `up` (`[neurons, width]`) and, as the file has it, a row per output for
/// `down` (`[width, neurons]`).
#[derive(Debug, Clone)]
pub struct ExpertFloats {
    pub width: usize,
    pub neurons: usize,
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub down: Vec<f32>,
    /// Bytes the three take in the file.
    pub stored_bytes: usize,
}

/// Expert `expert` of layer `layer`, out of `f`: only its part of each bank is
/// read.
///
/// # Errors
/// A bank that is missing, has no such expert, or does not read.
pub fn expert_floats(f: &GgufFile, layer: usize, expert: usize) -> Result<ExpertFloats, String> {
    floats(f, |p| {
        let bank = format!("blk.{layer}.ffn_{p}_exps.weight");
        if f.tensor(&bank).is_some() { (bank, expert) } else { (format!("blk.{layer}.ffn_{p}_exps.{expert}.weight"), 0) }
    })
}

/// The whole dense FFN of layer `layer`, out of `f`.
///
/// # Errors
/// A weight that is missing or does not read.
pub fn dense_floats(f: &GgufFile, layer: usize) -> Result<ExpertFloats, String> {
    floats(f, |p| (format!("blk.{layer}.ffn_{p}.weight"), 0))
}

/// `at` names the tensor of `gate`, `up` or `down`, and the slot in it.
fn floats(f: &GgufFile, at: impl Fn(&str) -> (String, usize)) -> Result<ExpertFloats, String> {
    // (values, in, out, stored bytes)
    let part = |p: &str| -> Result<(Vec<f32>, usize, usize, usize), String> {
        let (name, slot) = at(p);
        let info = f.tensor(&name).ok_or_else(|| format!("the file has no {name}"))?;
        let dims = info.dims.iter().map(|&d| usize::try_from(d).map_err(|e| e.to_string())).collect::<Result<Vec<_>, _>>()?;
        let (inp, out, n) = match *dims.as_slice() {
            [inp, out] => (inp, out, 1),
            [inp, out, n] => (inp, out, n),
            _ => return Err(format!("{name}: dims {dims:?}")),
        };
        if slot >= n {
            return Err(format!("{name}: no expert {slot} among {n}"));
        }
        let blocks = f.tensor_mapped(&name).map_err(|e| e.to_string())?;
        let bytes: &[u8] = &blocks;
        let each = bytes.len() / n;
        let v = crate::gguf::dequantize(info.dtype, &bytes[slot * each..(slot + 1) * each])?;
        if v.len() != inp * out {
            return Err(format!("{name}: {} values for {inp}x{out}", v.len()));
        }
        Ok((v, inp, out, each))
    };
    let (gate, width, neurons, a) = part("gate")?;
    let (up, w2, n2, b) = part("up")?;
    let (down, n3, w3, c) = part("down")?;
    if (w2, n2, w3, n3) != (width, neurons, width, neurons) {
        return Err(format!("{}: gate {width}->{neurons}, up {w2}->{n2}, down {n3}->{w3}", at("gate").0));
    }
    Ok(ExpertFloats { width, neurons, gate, up, down, stored_bytes: a + b + c })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::CausalLm;
    use crate::onboard::toys::Toy;
    use crate::onboard::{Block, Options, onboard_gguf};

    fn swiglu(w: &ExpertFloats, x: &[f32]) -> Vec<f32> {
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f32>();
        let fire: Vec<f32> = w
            .gate
            .chunks(w.width)
            .zip(w.up.chunks(w.width))
            .map(|(g, u)| {
                let g = dot(g, x);
                g / (1.0 + (-g).exp()) * dot(u, x)
            })
            .collect();
        w.down.chunks(w.neurons).map(|d| dot(d, &fire)).collect()
    }

    /// The length of `a - b`, as a part of `a`'s.
    fn apart(a: &[f32], b: &[f32]) -> f32 {
        let off: f32 = a.iter().zip(b).map(|(a, b)| (a - b).powi(2)).sum();
        (off / a.iter().map(|a| a * a).sum::<f32>()).sqrt()
    }

    /// The rows, routing weights and file weights together give what the layer
    /// computes: every expert's own output, and the sum over the experts.
    #[test]
    fn rows_and_floats_give_back_the_layer() {
        let device = crate::backend::cpu_device();
        // Over blocks the native kernels round what they are given to int8.
        for (blocks, near) in [(false, 1e-5), (true, 0.03)] {
            let file = Toy::routed().file(blocks);
            let g = onboard_gguf(&file, &device, Options::default()).expect("the toy loads").graph;
            let f = GgufFile::open_sharded(&file).expect("its header");
            let ids: Vec<u32> = (1..24).collect();
            let run = || {
                let mut cache = g.new_cache();
                g.forward(&ids, 0, &mut cache, &device).into_data().convert::<f32>().try_into_vec::<f32>().expect("logits")
            };
            let plain = run();
            let (watched, seen) = watching(&[1], run);
            assert_eq!(plain, watched, "watching changes nothing");
            assert_eq!(seen.keys().copied().collect::<Vec<_>>(), [1], "only the layer asked for");
            let rows = &seen[&1];
            assert_eq!(rows.x.len(), ids.len() * rows.width);
            let r = g.nodes.iter().find_map(|n| match &n.block {
                Block::Routed(r) if r.layer == 1 => Some(r),
                _ => None,
            });
            let r = r.expect("a routed layer");
            assert_eq!(rows.experts.iter().map(Vec::len).sum::<usize>(), ids.len() * r.top_k);
            let mut sum = vec![0f32; rows.x.len()];
            for (e, mine) in rows.experts.iter().enumerate() {
                let w = expert_floats(&f, 1, e).expect("its weights");
                for &(row, weight) in mine {
                    let x = &rows.x[row * rows.width..][..rows.width];
                    let y = swiglu(&w, x);
                    let ran = r.pool.home(1, e).run(x, 1, rows.width);
                    let off = apart(&y, &ran);
                    assert!(off < near, "blocks {blocks}, expert {e} row {row}: {off}");
                    sum[row * rows.width..][..rows.width].iter_mut().zip(&y).for_each(|(s, y)| *s += weight * y);
                }
            }
            let x = Tensor::<2>::from_data(burn::tensor::TensorData::new(rows.x.clone(), [ids.len(), rows.width]), &device);
            let y = super::super::run::routed(r, x.unsqueeze::<3>(), false).into_data().convert::<f32>().try_into_vec::<f32>().expect("the layer");
            let off = apart(&sum, &y);
            assert!(off < near, "blocks {blocks}, the layer: {off}");
        }
    }

    /// A dense FFN worked out from the file's floats in the model's place gives
    /// the model's logits; one that gives nothing does not.
    #[test]
    fn replacing_a_dense_ffn() {
        let device = crate::backend::cpu_device();
        let file = Toy::plain().file(false);
        let g = onboard_gguf(&file, &device, Options::default()).expect("the toy loads").graph;
        let f = GgufFile::open_sharded(&file).expect("its header");
        let ids: Vec<u32> = (1..24).collect();
        let run = || {
            let mut cache = g.new_cache();
            g.forward(&ids, 0, &mut cache, &device).into_data().convert::<f32>().try_into_vec::<f32>().expect("logits")
        };
        let plain = run();
        let layers: Vec<ExpertFloats> = (0..g.ffn_nodes().len()).map(|l| dense_floats(&f, l).expect("its weights")).collect();
        let same = replacing(
            move |l, x| {
                let v = x.clone().into_data().convert::<f32>().try_into_vec::<f32>().expect("input");
                let y: Vec<f32> = v.chunks(x.dims()[1]).flat_map(|x| swiglu(&layers[l], x)).collect();
                Some(Tensor::from_data(burn::tensor::TensorData::new(y, x.dims()), &x.device()))
            },
            run,
        );
        assert!(apart(&plain, &same) < 1e-4, "{}", apart(&plain, &same));
        let none = replacing(|_, x| Some(x.zeros_like()), run);
        assert!(apart(&plain, &none) > 1e-2, "the FFNs were really replaced");
        assert_eq!(plain, run(), "and are the model's own again");
    }

    #[test]
    fn nothing_is_kept_outside_watching() {
        let device = crate::backend::cpu_device();
        let g = Toy::routed().graph(&device);
        let mut cache = g.new_cache();
        let _ = g.forward(&[1, 2, 3], 0, &mut cache, &device);
        assert!(SEEN.with(|s| s.borrow().is_none()));
    }
}
