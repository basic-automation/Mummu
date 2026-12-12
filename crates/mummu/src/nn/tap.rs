//! **Layer taps**: record any layer's `(input, output)` pairs while a model
//! runs, the calibration data layer-wise distillation ([`crate::distill`])
//! trains a student node on.
//!
//! A layer is identified by its address ([`id`]); a layer records only
//! while it is watched ([`watch`]), so the hook costs one relaxed load when
//! nothing is being distilled. Every model's layers can be tapped: the
//! shared expert-pool layer ([`super::onboard::MoeLayer`]) and the LSTM
//! record through here.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use burn::tensor::Tensor;

/// One recorded call: host `[rows, cols]` input and output.
#[derive(Clone, Debug)]
pub struct Pair {
    pub x: Vec<f32>,
    pub x_shape: [usize; 2],
    pub y: Vec<f32>,
    pub y_shape: [usize; 2],
}

static ON: AtomicBool = AtomicBool::new(false);
static REC: Mutex<Option<HashMap<usize, Vec<Pair>>>> = Mutex::new(None);

thread_local! {
    /// The layer currently recording on this thread, so a layer whose
    /// forward calls its own dense form records once.
    static INSIDE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// A layer's tap id: its address.
#[must_use]
pub fn id<T>(layer: &T) -> usize {
    std::ptr::from_ref(layer) as usize
}

/// Start recording layer `id`.
pub fn watch(id: usize) {
    REC.lock().expect("tap").get_or_insert_with(HashMap::new).entry(id).or_default();
    ON.store(true, Ordering::Relaxed);
}

/// Stop recording `id` and return what it recorded.
#[must_use]
pub fn take(id: usize) -> Vec<Pair> {
    let mut g = REC.lock().expect("tap");
    let out = g.as_mut().and_then(|m| m.remove(&id)).unwrap_or_default();
    if g.as_ref().is_none_or(HashMap::is_empty) {
        ON.store(false, Ordering::Relaxed);
    }
    out
}

/// Whether `id` is watched (cheap when nothing is).
#[must_use]
pub fn watched(id: usize) -> bool {
    ON.load(Ordering::Relaxed) && INSIDE.with(std::cell::Cell::get) != id && REC.lock().expect("tap").as_ref().is_some_and(|m| m.contains_key(&id))
}

fn host<const D: usize>(t: &Tensor<D>) -> Vec<f32> {
    t.clone().into_data().convert::<f32>().try_into_vec::<f32>().expect("tap readback")
}

fn rows<const D: usize>(t: &Tensor<D>) -> [usize; 2] {
    let d = t.dims();
    let c = d[D - 1];
    [d.iter().product::<usize>() / c.max(1), c]
}

/// Run `f` on `x` as layer `id`, recording the pair when watched.
pub fn run<const D: usize>(id: usize, x: Tensor<D>, f: impl FnOnce(Tensor<D>) -> Tensor<D>) -> Tensor<D> {
    if !watched(id) {
        return f(x);
    }
    let (xs, xh) = (rows(&x), host(&x));
    let prev = INSIDE.with(|c| c.replace(id));
    let y = f(x);
    INSIDE.with(|c| c.set(prev));
    let pair = Pair { x: xh, x_shape: xs, y: host(&y), y_shape: rows(&y) };
    if let Some(v) = REC.lock().expect("tap").as_mut().and_then(|m| m.get_mut(&id)) {
        v.push(pair);
    }
    y
}
