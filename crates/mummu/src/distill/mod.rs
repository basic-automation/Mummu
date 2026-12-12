//! **Generic layer-wise distillation** (feature `distill`): train a student
//! node to stand in for any teacher node of any model.
//!
//! 1. **Record**: run the model on calibration data with the teacher layer
//!    tapped ([`crate::nn::tap`]): every call's `(input, output)` is kept.
//!    Any pool layer ([`crate::nn::onboard::MoeLayer`]) and any LSTM can be
//!    tapped, so this works for every model's nodes.
//! 2. **Fit** ([`fit_layer`]): train the student on those pairs with MSE
//!    (plus an optional end-task loss on the student's output) with Adam.
//! 3. **Fine-tune** ([`finetune`]): optionally train end to end, the rest of
//!    the model frozen: the caller's loss closure runs the student inside
//!    the model (on the autodiff device) and returns a scalar.
//!
//! The student is any burn module that maps `[rows, in]` to `[rows, out]`
//! ([`Student`]); [`crate::nn::bidelta::BiDelta`] (an LSTM's `DeltaNet`
//! replacement) is the first.

use burn::module::AutodiffModule;
use burn::optim::{AdamConfig, GradientsParams};
use burn::tensor::{Device, Tensor, TensorData};

pub use crate::nn::tap::Pair;

/// A trainable stand-in for one layer.
pub trait Student: AutodiffModule + Clone {
    /// `[rows, in]` → `[rows, out]`, differentiable on an autodiff device.
    fn run(&self, x: Tensor<2>) -> Tensor<2>;
}

/// Record a layer's calls while `drive` runs the model.
pub fn record<T>(layer: &T, drive: impl FnOnce()) -> Vec<Pair> {
    let id = crate::nn::tap::id(layer);
    crate::nn::tap::watch(id);
    drive();
    crate::nn::tap::take(id)
}

/// [`record`] for several layers in one pass of `drive`.
pub fn record_many(ids: &[usize], drive: impl FnOnce()) -> Vec<Vec<Pair>> {
    for &id in ids {
        crate::nn::tap::watch(id);
    }
    drive();
    ids.iter().map(|&id| crate::nn::tap::take(id)).collect()
}

/// Training settings for [`fit_layer`].
#[derive(Clone, Debug)]
pub struct FitConfig {
    pub steps: usize,
    pub lr: f64,
    /// Pairs per step.
    pub batch: usize,
    /// Pairs held out for the report (taken from the end).
    pub held_out: usize,
    pub seed: u64,
    /// Print progress every this many steps (0: never).
    pub log_every: usize,
}

impl Default for FitConfig {
    fn default() -> Self {
        Self { steps: 2000, lr: 1e-3, batch: 4, held_out: 8, seed: 0x5EED, log_every: 100 }
    }
}

/// Error of a student on held-out pairs: MSE relative to the target's
/// variance (0 = exact, 1 = no better than the mean).
#[derive(Clone, Copy, Debug, Default)]
pub struct Fit {
    pub before: f64,
    pub after: f64,
}

fn up(p: &[f32], shape: [usize; 2], dev: &Device) -> Tensor<2> {
    Tensor::<1>::from_data(TensorData::new(p.to_vec(), [p.len()]), (dev, crate::backend::float_dtype(dev))).reshape(shape)
}

fn scalar(t: Tensor<1>) -> f64 {
    f64::from(t.into_data().convert::<f32>().try_into_vec::<f32>().expect("readback")[0])
}

/// Relative MSE of `student` on `pairs` (evaluated on `dev`).
pub fn rel_mse<S: Student>(student: &S, pairs: &[Pair], dev: &Device) -> f64 {
    let (mut e, mut v) = (0.0f64, 0.0f64);
    for p in pairs {
        let y = student.run(up(&p.x, p.x_shape, dev));
        let t = up(&p.y, p.y_shape, dev);
        e += scalar((y - t.clone()).powf_scalar(2.0).sum().detach());
        let mean = p.y.iter().map(|&a| f64::from(a)).sum::<f64>() / p.y.len().max(1) as f64;
        v += p.y.iter().map(|&a| (f64::from(a) - mean).powi(2)).sum::<f64>();
        drop(t);
    }
    e / v.max(1e-30)
}

/// Train `student` (on the autodiff device `ad`) to reproduce the teacher's
/// recorded `pairs`: MSE, plus `task(student_out, teacher_out)` when given
/// (an end-task loss, e.g. the next layer's view of the output).
pub fn fit_layer<S: Student>(
    mut student: S,
    pairs: &[Pair],
    ad: &Device,
    cfg: &FitConfig,
    task: Option<&dyn Fn(Tensor<2>, Tensor<2>) -> Tensor<1>>,
) -> (S, Fit) {
    let ho = cfg.held_out.min(pairs.len() / 4);
    let (train, test) = pairs.split_at(pairs.len() - ho);
    let before = rel_mse(&student.valid(), test, &ad.clone().inner());
    let mut opt = AdamConfig::new().init();
    let mut rng = cfg.seed;
    let t0 = std::time::Instant::now();
    for step in 1..=cfg.steps {
        let mut loss: Option<Tensor<1>> = None;
        for _ in 0..cfg.batch.max(1) {
            rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            let p = &train[(rng >> 33) as usize % train.len()];
            let y = student.run(up(&p.x, p.x_shape, ad));
            let t = up(&p.y, p.y_shape, ad);
            let mut l = (y.clone() - t.clone()).powf_scalar(2.0).mean();
            if let Some(f) = task {
                l = l + f(y, t);
            }
            loss = Some(match loss {
                Some(a) => a + l,
                None => l,
            });
        }
        let loss = loss.expect("batch").div_scalar(cfg.batch.max(1) as f32);
        if cfg.log_every > 0 && (step % cfg.log_every == 0 || step == 1) {
            eprintln!("  step {step}: loss {:.4e} ({:.0}s)", scalar(loss.clone().detach()), t0.elapsed().as_secs_f64());
        }
        let grads = GradientsParams::from_grads(loss.backward(), &student);
        student = opt.step(cfg.lr, student, grads);
    }
    let after = rel_mse(&student.valid(), test, &ad.clone().inner());
    (student, Fit { before, after })
}

/// End-to-end fine-tune: `steps` Adam steps on `loss(&module, step)`, which
/// runs the module inside the (frozen) rest of the model and returns a
/// scalar. Only the module's parameters move.
pub fn finetune<M: AutodiffModule>(mut module: M, steps: usize, lr: f64, mut loss: impl FnMut(&M, usize) -> Tensor<1>) -> M {
    let mut opt = AdamConfig::new().init();
    for step in 1..=steps {
        let l = loss(&module, step);
        let grads = GradientsParams::from_grads(l.backward(), &module);
        module = opt.step(lr, module, grads);
    }
    module
}

/// A [`crate::nn::bidelta::BiDelta`] with its config: the LSTM student.
#[derive(Debug, burn::module::Module)]
pub struct LstmStudent {
    pub net: crate::nn::bidelta::BiDelta,
    #[module(skip)]
    pub cfg: crate::nn::gdn::GatedDeltaNetConfig,
}

impl Student for LstmStudent {
    fn run(&self, x: Tensor<2>) -> Tensor<2> {
        self.net.forward(x, &self.cfg)
    }
}

impl LstmStudent {
    /// Initialised from `lstm` ([`crate::nn::bidelta::BiDelta::from_lstm`]) on `dev`.
    #[must_use]
    pub fn from_lstm(lstm: &crate::nn::lstm::BiLstm, dev: &Device) -> Self {
        let (wih, b, _, h) = lstm.parts();
        let input = wih.dims()[0];
        let host = |t: Tensor<2>| t.into_data().convert::<f32>().try_into_vec::<f32>().expect("readback");
        let wih = host(wih);
        let b = host(b.unsqueeze::<2>());
        Self {
            net: crate::nn::bidelta::BiDelta::from_lstm(&wih, &b, input, h, dev),
            cfg: crate::nn::bidelta::config(input, h),
        }
    }
}
