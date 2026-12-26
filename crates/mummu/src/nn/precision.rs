//! **Load-time precision of float linears.** A checkpoint that stores its
//! linears as f32 or bf16 (the Qwen3.6-35B trunk is F32 in its file) reads
//! 4 or 2 bytes per weight every token. This registry lets auto convert
//! those linears to the existing packed formats (block-32 Q8 or Q4, the
//! same [`crate::quant::quantize_weight`] every quantized load uses) and
//! judge the result with the standard probes, like any lossy knob:
//! [`precision_knob`], setting 0 as loaded, 1 Q8, 2 Q4.
//!
//! A registered param keeps its float value (the knob can go back); the
//! packed copy is made when a setting asks for it and serves the param
//! through the one linear path ([`super::linear`]), which looks it up only
//! while some site is converted ([`ACTIVE`]).

use std::collections::HashMap;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use burn::module::{Module, ModuleVisitor, Param, ParamId};
use burn::tensor::{DType, Tensor};

use crate::quant::QuantPolicy;

const FLOAT: u8 = 0;
const Q8: u8 = 1;
const Q4: u8 = 2;

/// Sites currently converted: the linear path skips the lookup at 0.
static ACTIVE: AtomicUsize = AtomicUsize::new(0);

/// One float linear weight that auto may convert.
pub struct Site {
    w: Tensor<2>,
    group: String,
    mode: AtomicU8,
    packed: Mutex<Option<Tensor<2>>>,
}

fn registry() -> &'static RwLock<HashMap<ParamId, Arc<Site>>> {
    static R: OnceLock<RwLock<HashMap<ParamId, Arc<Site>>>> = OnceLock::new();
    R.get_or_init(RwLock::default)
}

/// The packed weight serving `id`, when its site is converted.
#[must_use]
pub fn converted(id: &ParamId) -> Option<Tensor<2>> {
    if ACTIVE.load(Ordering::Relaxed) == 0 {
        return None;
    }
    let s = registry().read().ok()?.get(id).cloned()?;
    if s.mode.load(Ordering::Relaxed) == FLOAT {
        return None;
    }
    s.packed.lock().ok()?.clone()
}

/// Is weight `w` of param `id` worth converting (see [`register`])?
fn worth<const D: usize>(id: &ParamId, w: &Tensor<D>) -> bool {
    matches!(w.dtype(), DType::F32 | DType::BF16 | DType::F16) && QuantPolicy::Q4.eligible(&w.dims()) && super::kquant::site(id).is_none()
}

/// Register weight `w` (`[in, out]`) of param `id` under `group` when it
/// is worth converting: a float dtype, a Q8/Q4-eligible shape, not a
/// native k-quant site (idempotent).
pub fn register(id: ParamId, w: Tensor<2>, group: &str) {
    if worth(&id, &w)
        && let Ok(mut r) = registry().write()
    {
        r.entry(id).or_insert_with(|| Arc::new(Site { w, group: group.to_string(), mode: AtomicU8::new(FLOAT), packed: Mutex::new(None) }));
    }
}

/// Forget the sites of `ids`: their model is gone, and a site holds its
/// weight.
pub fn unregister(ids: &[ParamId]) {
    if let Ok(mut r) = registry().write() {
        for s in ids.iter().filter_map(|id| r.remove(id)) {
            s.set_mode(FLOAT);
        }
    }
}

/// Register every convertible 2-D float param of `m` under `group`.
pub fn register_module<M: Module>(m: &M, group: &str) {
    struct V<'a>(&'a str);
    impl ModuleVisitor for V<'_> {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            if D == 2 {
                let t = param.val();
                // Before the reshape: it writes out the placeholder of a
                // native weight, 2 s of them in a 1.2B model.
                if !worth(&param.id, &t) {
                    return;
                }
                let d = t.dims();
                register(param.id, t.reshape([d[0], d[1]]), self.0);
            }
        }
    }
    m.visit(&mut V(group));
}

/// Sites registered under `group`.
fn sites(group: &str) -> Vec<Arc<Site>> {
    registry().read().map_or_else(|_| Vec::new(), |r| r.values().filter(|s| s.group == group).cloned().collect())
}

/// Bytes the converted copies of `sites` take at `mode` (the float stays).
fn extra_bytes(sites: &[Arc<Site>], mode: u8) -> u64 {
    let n: u64 = sites.iter().map(|s| s.w.dims().iter().product::<usize>() as u64).sum();
    match mode {
        Q8 => n + n / 8,
        Q4 => n / 2 + n / 8,
        _ => 0,
    }
}

impl Site {
    fn set_mode(&self, mode: u8) {
        let was = self.mode.load(Ordering::Relaxed);
        let packed = || self.packed.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if mode == FLOAT {
            *packed() = None;
        } else if was != mode || packed().is_none() {
            *packed() = None; // drop the other conversion first
            // Converted outside the lock: the pool's threads share that work,
            // and one that waits for this lock does none.
            let policy = if mode == Q8 { QuantPolicy::Q8 } else { QuantPolicy::Q4 };
            let f = if self.w.dtype() == DType::F32 { self.w.clone() } else { self.w.clone().cast(DType::F32) };
            let q = crate::quant::quantize_weight(policy, f);
            *packed() = Some(q);
        }
        self.mode.store(mode, Ordering::Relaxed);
        match (was == FLOAT, mode == FLOAT) {
            (true, false) => {
                ACTIVE.fetch_add(1, Ordering::Relaxed);
            }
            (false, true) => {
                ACTIVE.fetch_sub(1, Ordering::Relaxed);
            }
            _ => {}
        }
    }
}

/// The auto knob over every float linear registered under `group`:
/// setting 0 as loaded, 1 block-32 Q8, 2 block-32 Q4 (both lossy, judged
/// by the standard probes). A setting whose packed copies do not fit in
/// half of `MemAvailable` stays as loaded. `None`: no float linears.
#[must_use]
pub fn precision_knob(group: &str) -> Option<(crate::auto::Knob, Box<dyn Fn(usize)>)> {
    let sites = sites(group);
    if sites.is_empty() {
        return None;
    }
    Some((
        crate::auto::Knob { name: "float-linears".into(), settings: 3, raced_inside: false },
        Box::new(move |s| {
            let mode = match s {
                1 => Q8,
                2 => Q4,
                _ => FLOAT,
            };
            let fits = crate::auto::mem_available_bytes().is_none_or(|a| extra_bytes(&sites, mode) <= a / 2);
            let mode = if fits { mode } else { FLOAT };
            sites.iter().for_each(|site| {
                crate::init::checkpoint();
                site.set_mode(mode);
            });
        }),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Converted, a linear runs its packed copy; back at 0, the float.
    #[test]
    fn the_knob_converts_and_restores() {
        use burn::tensor::Distribution;
        let dev = crate::backend::cpu_device();
        let w = Tensor::<2>::random([256, 256], Distribution::Uniform(-1.0, 1.0), &dev);
        let lin = crate::nn::linear_from(w, None);
        let group = "precision-test";
        register_module(&lin, group);
        let x = Tensor::<2>::random([2, 256], Distribution::Uniform(-1.0, 1.0), &dev);
        let v = |t: Tensor<2>| t.into_data().convert::<f32>().try_to_vec::<f32>().unwrap();
        let float = v(crate::nn::linear2(&lin, x.clone()));
        let (_, set) = precision_knob(group).expect("one float linear");
        set(1);
        let q8 = v(crate::nn::linear2(&lin, x.clone()));
        let d = float.iter().zip(&q8).fold(0f32, |d, (a, b)| d.max((a - b).abs()));
        assert!(d > 0.0 && d < 0.5, "Q8 is close, not identical: {d}");
        set(0);
        assert_eq!(float, v(crate::nn::linear2(&lin, x)));
    }
}
