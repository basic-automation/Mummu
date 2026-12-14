//! **Causal gated `DeltaNet` with bounded lookahead**: the streaming student
//! for a bidirectional LSTM ([`super::lstm::BiLstm`]). Same `[T, in]` →
//! `[T, 2H]` contract as [`super::bidelta::BiDelta`] (and the same weights
//! and initialisation), but the backward half no longer reads to the end of
//! the sequence: at step `t` it runs over `x[t ..= t + L]` only (reversed,
//! from an empty state), so output `t` depends on at most `L` future rows.
//! The forward half is the ordinary causal recurrence and carries its state.
//!
//! A stream therefore emits row `t` once row `t + L` has arrived, with
//! `O(L)` work per row for the backward window (`L` = [`LookDelta::lookahead`],
//! typically 8–16 phonemes).
//!
//! Training is batched ([`LookDelta::forward_batch`]): sentences padded to
//! one length, with every window position past a sentence's end reading a
//! zero row. Zero rows leave a fresh `DeltaNet` state untouched (no biases
//! before the recurrence, `SiLU(0) = 0`, so `k = v = 0`), so a padded window
//! computes exactly the truncated one.

use burn::module::Module;
use burn::tensor::{Device, Int, Tensor, TensorData};

use super::bidelta::BiDelta;
use super::gdn::{DeltaState, GatedDeltaNetConfig};

/// See the module docs.
#[derive(Module, Debug)]
pub struct LookDelta {
    pub net: BiDelta,
    /// Future rows the backward half may read.
    #[module(skip)]
    pub lookahead: usize,
}

/// Gather indices for the backward windows of a padded batch: for sentence
/// `b` (length `lens[b]`, padded to `t`) and step `s`, window entry `j`
/// (`0..=la`, oldest first after reversal) reads row `s + la - j` when that
/// row is inside the sentence, else the zero row `b · t` past the end.
fn window_index(lens: &[usize], t: usize, la: usize) -> Vec<i32> {
    let zero = lens.len() * t;
    let mut v = Vec::with_capacity(zero * (la + 1));
    for (b, &len) in lens.iter().enumerate() {
        for s in 0..t {
            for j in 0..=la {
                let r = s + la - j;
                v.push(i32::try_from(if s < len && r < len { b * t + r } else { zero }).expect("index fits i32"));
            }
        }
    }
    v
}

impl LookDelta {
    /// Initialised from a bidirectional LSTM like [`BiDelta::from_lstm`].
    #[must_use]
    pub fn from_lstm(wih: &[f32], b: &[f32], input: usize, hidden: usize, lookahead: usize, dev: &Device) -> Self {
        Self { net: BiDelta::from_lstm(wih, b, input, hidden, dev), lookahead }
    }

    /// `x` `[T, in]` → `[T, 2H]`.
    #[must_use]
    pub fn forward(&self, x: Tensor<2>, cfg: &GatedDeltaNetConfig) -> Tensor<2> {
        let t = x.dims()[0];
        self.forward_batch(x.unsqueeze::<3>(), &[t], cfg).squeeze_dim::<2>(0)
    }

    /// A padded batch `x` `[B, T, in]` with true lengths `lens` →
    /// `[B, T, 2H]` (rows past a length are unspecified).
    #[must_use]
    pub fn forward_batch(&self, x: Tensor<3>, lens: &[usize], cfg: &GatedDeltaNetConfig) -> Tensor<3> {
        let [b, t, input] = x.dims();
        let dev = x.device();
        let la = self.lookahead;
        let f = self.net.fwd.forward(x.clone(), cfg, &mut DeltaState::empty(), None);
        let flat = Tensor::cat(vec![x.reshape([b * t, input]), Tensor::zeros([1, input], (&dev, crate::backend::float_dtype(&dev)))], 0);
        let idx = window_index(lens, t, la);
        let n = idx.len();
        let idx = Tensor::<1, Int>::from_data(TensorData::new(idx, [n]), (&dev, crate::backend::int_dtype(&dev)));
        let win = flat.select(0, idx).reshape([b * t, la + 1, input]);
        let r = self.net.rev.forward(win, cfg, &mut DeltaState::empty(), None); // [b·t, la+1, H]
        let h = r.dims()[2];
        let r = r.narrow(1, la, 1).reshape([b, t, h]);
        Tensor::cat(vec![f, r], 2)
    }

    /// Named host tensors: [`BiDelta::tensors`] plus `lookahead` (one value).
    #[must_use]
    pub fn tensors(&self) -> Vec<(String, Vec<f32>, Vec<usize>)> {
        let mut v = self.net.tensors();
        #[allow(clippy::cast_precision_loss)]
        v.push(("lookahead".into(), vec![self.lookahead as f32], vec![1]));
        v
    }

    /// Rebuild from [`Self::tensors`]' names.
    ///
    /// # Errors
    /// A tensor is missing or mis-sized.
    pub fn from_tensors(cfg: &GatedDeltaNetConfig, dev: &Device, get: &dyn Fn(&str) -> Option<Vec<f32>>) -> Result<Self, String> {
        let la = get("lookahead").and_then(|v| v.first().copied()).ok_or("missing lookahead")?;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        Ok(Self { net: BiDelta::from_tensors(cfg, dev, get)?, lookahead: la as usize })
    }
}

/// Install (`Some`: tensors named `{prefix}.…`, as [`LookDelta::tensors`])
/// or remove (`None`) a [`LookDelta`] in place of `lstm`.
///
/// # Errors
/// The student is missing or mis-shaped (nothing is installed then).
pub fn install(
    lstm: &super::lstm::BiLstm,
    prefix: &str,
    tensors: Option<&std::collections::HashMap<String, Vec<f32>>>,
    dev: &Device,
) -> Result<(), String> {
    let Some(t) = tensors else {
        lstm.set_replacement(None);
        return Ok(());
    };
    let cfg = super::bidelta::config(lstm.input_dim(), lstm.hidden());
    let net = std::sync::Arc::new(LookDelta::from_tensors(&cfg, dev, &|n| t.get(&format!("{prefix}.{n}")).cloned())?);
    lstm.set_replacement(Some(std::sync::Arc::new(move |x| net.forward(x, &cfg))));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Output `t` must not change when rows beyond `t + L` change, and a
    /// padded batch row must equal the same sentence run alone.
    #[test]
    fn lookahead_is_bounded_and_padding_is_exact() {
        let dev = crate::backend::cpu_device();
        let (input, hidden, la, t) = (8usize, 8usize, 3usize, 12usize);
        let mut s = 7u64;
        let mut rnd = |n: usize| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
                })
                .collect()
        };
        let wih = rnd(input * 8 * hidden);
        let b = rnd(8 * hidden);
        let m = LookDelta::from_lstm(&wih, &b, input, hidden, la, &dev);
        let cfg = super::super::bidelta::config(input, hidden);
        let up = |v: Vec<f32>, r: usize| Tensor::<1>::from_data(TensorData::new(v, [r * input]), (&dev, crate::backend::float_dtype(&dev))).reshape([r, input]);
        let host = |x: Tensor<2>| x.into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
        let xa = rnd(t * input);
        let mut xb = xa.clone();
        for v in &mut xb[(5 + la + 1) * input..] {
            *v += 1.0;
        }
        let ya = host(m.forward(up(xa.clone(), t), &cfg));
        let yb = host(m.forward(up(xb, t), &cfg));
        let w = 2 * hidden;
        for r in 0..=5 {
            for c in 0..w {
                assert!((ya[r * w + c] - yb[r * w + c]).abs() < 1e-5, "row {r} saw past its lookahead");
            }
        }
        assert!((5 + la + 1..t).any(|r| (0..w).any(|c| (ya[r * w + c] - yb[r * w + c]).abs() > 1e-4)));
        // Batch: the sentence (length t-4) padded with garbage to t.
        let short = t - 4;
        let alone = host(m.forward(up(xa[..short * input].to_vec(), short), &cfg));
        let mut padded = xa[..short * input].to_vec();
        padded.extend(rnd(4 * input));
        let pb = up([xa.clone(), padded].concat(), 2 * t).reshape([2, t, input]);
        let yb = m.forward_batch(pb, &[t, short], &cfg).narrow(0, 1, 1).reshape([t, w]);
        let yb = host(yb);
        for r in 0..short {
            for c in 0..w {
                assert!((alone[r * w + c] - yb[r * w + c]).abs() < 1e-4, "padded row {r} col {c}: {} vs {}", alone[r * w + c], yb[r * w + c]);
            }
        }
    }
}
