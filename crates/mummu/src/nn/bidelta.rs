//! **Bidirectional gated `DeltaNet`**: two [`GatedDeltaNet`] blocks (the one
//! implementation in [`super::gdn`]), one over the sequence and one over it
//! reversed, outputs concatenated. The drop-in student for a bidirectional
//! LSTM ([`super::lstm::BiLstm`]): same `[T, in]` → `[T, 2H]` contract, but
//! the recurrence is the chunkwise-parallel delta rule instead of `T`
//! sequential matvecs, and the forward half carries a [`DeltaState`] across
//! calls (streaming needs only the reverse half's window as lookahead).
//!
//! Each half's out-projection maps the `H`-wide value heads to `H` (not back
//! to the input width), so the pair's output has the LSTM's shape.
//! [`BiDelta::from_lstm`] initialises from the LSTM's input weights where
//! the two cells line up: values ← the candidate (`g`) gate, the output gate
//! `z` ← the output (`o`) gate, β ← the input gate and the decay ← the
//! forget gate (per-head means), the conv as a pass-through, the
//! out-projection as the identity; q/k start random. The rest is learned by
//! layer-wise distillation ([`crate::distill`]).

use burn::module::{Module, Param};
use burn::tensor::{Device, Tensor, TensorData};

use super::gdn::{DeltaState, GatedDeltaNet, GatedDeltaNetConfig, GdnGate, GdnL2};

/// See the module docs.
#[derive(Module, Debug)]
pub struct BiDelta {
    pub fwd: GatedDeltaNet,
    pub rev: GatedDeltaNet,
}

/// The `DeltaNet` shape for an LSTM of `input` features and `hidden` units
/// per direction: `hidden / d_state` heads of `d_state` (128, or `hidden`
/// when not a multiple).
#[must_use]
pub fn config(input: usize, hidden: usize) -> GatedDeltaNetConfig {
    let ds = if hidden % 128 == 0 { 128 } else { hidden };
    GatedDeltaNetConfig {
        hidden_size: input,
        conv_kernel: 4,
        d_inner: hidden,
        d_state: ds,
        n_k_heads: hidden / ds,
        n_v_heads: hidden / ds,
        eps: 1e-6,
        gate: GdnGate::Sigmoid,
        l2: GdnL2::AddEps,
    }
}

fn up<const D: usize>(v: Vec<f32>, shape: [usize; D], dev: &Device) -> Tensor<D> {
    Tensor::<1>::from_data(TensorData::new(v, [shape.iter().product::<usize>()]), (dev, crate::backend::float_dtype(dev))).reshape(shape)
}

/// splitmix64 normal-ish (sum of uniforms) values, deterministic.
fn randn(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed;
    let mut next = || {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32
    };
    (0..n).map(|_| ((next() + next() + next() - 1.5) * 2.0) * scale).collect()
}

impl BiDelta {
    /// Initialise from a bidirectional LSTM: `wih` host `[in][8H]` (forward
    /// `i f g o` | reverse), `b` `[8H]`. See the module docs.
    #[must_use]
    pub fn from_lstm(wih: &[f32], b: &[f32], input: usize, hidden: usize, dev: &Device) -> Self {
        let cfg = config(input, hidden);
        let half = |d: usize| {
            let mut n = GatedDeltaNet::init(&cfg, dev);
            let h = hidden;
            let col = |gate: usize, j: usize, r: usize| wih[r * 8 * h + d * 4 * h + gate * h + j];
            let kd = cfg.key_dim();
            let cd = cfg.conv_dim();
            // qkv: q ← o gate, k ← i gate, v ← g gate (key_dim = H).
            let mut qkv = randn(input * cd, 0x51D0 + d as u64, (1.0 / input as f32).sqrt());
            for r in 0..input {
                for j in 0..h.min(kd) {
                    qkv[r * cd + j] = col(3, j, r);
                    qkv[r * cd + kd + j] = col(0, j, r);
                }
                for j in 0..h {
                    qkv[r * cd + 2 * kd + j] = col(2, j, r);
                }
            }
            n.qkv_proj.weight = Param::from_tensor(up(qkv, [input, cd], dev));
            let z: Vec<f32> = (0..input).flat_map(|r| (0..h).map(move |j| (r, j))).map(|(r, j)| col(3, j, r)).collect();
            n.z_proj.weight = Param::from_tensor(up(z, [input, h], dev));
            let hv = cfg.n_v_heads;
            let ds = cfg.d_state;
            let head_mean = |gate: usize, sign: f32| -> Vec<f32> {
                (0..input)
                    .flat_map(|r| (0..hv).map(move |hd| (r, hd)))
                    .map(|(r, hd)| sign * (0..ds).map(|e| col(gate, hd * ds + e, r)).sum::<f32>() / ds as f32)
                    .collect()
            };
            n.beta_proj.weight = Param::from_tensor(up(head_mean(0, 1.0), [input, hv], dev));
            // log σ(f) = -softplus(-f): α = -f, a = -1.
            n.alpha_proj.weight = Param::from_tensor(up(head_mean(1, -1.0), [input, hv], dev));
            let fb: Vec<f32> = (0..hv).map(|hd| -(0..ds).map(|e| b[d * 4 * h + h + hd * ds + e]).sum::<f32>() / ds as f32).collect();
            n.dt_bias = Param::from_tensor(up(fb, [hv], dev));
            n.a = Param::from_tensor(up(vec![-1.0; hv], [hv], dev));
            let k = cfg.conv_kernel;
            let mut cw = vec![0.0f32; cd * k];
            for c in 0..cd {
                cw[c * k + k - 1] = 1.0;
            }
            n.conv1d.weight = Param::from_tensor(up(cw, [cd, 1, k], dev));
            let mut eye = vec![0.0f32; h * h];
            for j in 0..h {
                eye[j * h + j] = 1.0;
            }
            n.out_proj = super::linear_from(up(eye, [h, h], dev), None);
            n
        };
        Self { fwd: half(0), rev: half(1) }
    }

    /// `x` `[T, in]` → `[T, 2H]` (forward | reverse), whole sequence.
    #[must_use]
    pub fn forward(&self, x: Tensor<2>, cfg: &GatedDeltaNetConfig) -> Tensor<2> {
        self.forward_with(x, cfg, &mut DeltaState::empty())
    }

    /// [`Self::forward`] with the forward half's state carried in `state`
    /// (a stream: the reverse half sees only this window).
    #[must_use]
    pub fn forward_with(&self, x: Tensor<2>, cfg: &GatedDeltaNetConfig, state: &mut DeltaState) -> Tensor<2> {
        let x = x.unsqueeze::<3>();
        let f = self.fwd.forward(x.clone(), cfg, state, None);
        let r = self.rev.forward(x.flip([1]), cfg, &mut DeltaState::empty(), None).flip([1]);
        Tensor::cat(vec![f, r], 2).squeeze_dim::<2>(0)
    }

    /// Named host tensors (for a safetensors file).
    #[must_use]
    pub fn tensors(&self) -> Vec<(String, Vec<f32>, Vec<usize>)> {
        let mut v = Vec::new();
        for (p, n) in [("fwd", &self.fwd), ("rev", &self.rev)] {
            let mut put = |name: &str, t: Tensor<2>| {
                let sh = t.dims().to_vec();
                v.push((format!("{p}.{name}"), t.into_data().convert::<f32>().try_into_vec::<f32>().expect("readback"), sh));
            };
            put("qkv", n.qkv_proj.weight.val());
            put("z", n.z_proj.weight.val());
            put("beta", n.beta_proj.weight.val());
            put("alpha", n.alpha_proj.weight.val());
            put("dt_bias", n.dt_bias.val().unsqueeze::<2>());
            put("a", n.a.val().unsqueeze::<2>());
            let cw = n.conv1d.weight.val();
            let [c, _, k] = cw.dims();
            put("conv", cw.reshape([c, k]));
            put("norm", n.norm.gamma.val().unsqueeze::<2>());
            put("out", n.out_proj.weight.val());
        }
        v
    }

    /// Rebuild from [`Self::tensors`]' names (`get(name)` → host data).
    ///
    /// # Errors
    /// A tensor is missing or mis-sized.
    pub fn from_tensors(cfg: &GatedDeltaNetConfig, dev: &Device, get: &dyn Fn(&str) -> Option<Vec<f32>>) -> Result<Self, String> {
        let half = |p: &str| -> Result<GatedDeltaNet, String> {
            let mut n = GatedDeltaNet::init(cfg, dev);
            let (i, h, hv, cd, k) = (cfg.hidden_size, cfg.d_inner, cfg.n_v_heads, cfg.conv_dim(), cfg.conv_kernel);
            let t = |name: &str, len: usize| -> Result<Vec<f32>, String> {
                let v = get(&format!("{p}.{name}")).ok_or_else(|| format!("missing {p}.{name}"))?;
                if v.len() == len { Ok(v) } else { Err(format!("{p}.{name}: {} values, want {len}", v.len())) }
            };
            n.qkv_proj.weight = Param::from_tensor(up(t("qkv", i * cd)?, [i, cd], dev));
            n.z_proj.weight = Param::from_tensor(up(t("z", i * h)?, [i, h], dev));
            n.beta_proj.weight = Param::from_tensor(up(t("beta", i * hv)?, [i, hv], dev));
            n.alpha_proj.weight = Param::from_tensor(up(t("alpha", i * hv)?, [i, hv], dev));
            n.dt_bias = Param::from_tensor(up(t("dt_bias", hv)?, [hv], dev));
            n.a = Param::from_tensor(up(t("a", hv)?, [hv], dev));
            n.conv1d.weight = Param::from_tensor(up(t("conv", cd * k)?, [cd, 1, k], dev));
            n.norm.gamma = Param::from_tensor(up(t("norm", cfg.d_state)?, [cfg.d_state], dev));
            n.out_proj = super::linear_from(up(t("out", h * h)?, [h, h], dev), None);
            Ok(n)
        };
        Ok(Self { fwd: half("fwd")?, rev: half("rev")? })
    }
}

/// Every F32 tensor of a safetensors file by name.
///
/// # Errors
/// The file cannot be read or parsed.
pub fn read_tensors(path: &std::path::Path) -> Result<std::collections::HashMap<String, Vec<f32>>, String> {
    let h = crate::safetensors::SafetensorsHeader::open(path).map_err(|e| e.to_string())?;
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    let mut m = std::collections::HashMap::new();
    for (name, e) in &h.tensors {
        if e.dtype != "F32" {
            return Err(format!("{name}: dtype {}", e.dtype));
        }
        let (a, b) = ((h.data_offset + e.offsets.0) as usize, (h.data_offset + e.offsets.1) as usize);
        let raw = bytes.get(a..b).ok_or_else(|| format!("{name}: data out of range"))?;
        m.insert(name.clone(), raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect());
    }
    Ok(m)
}

/// Install (`Some`: tensors named `{lstm name}.{fwd|rev}.…`, as
/// `examples/lstm-distill.rs` writes them) or remove (`None`) a
/// bidirectional `DeltaNet` in place of each named LSTM. Generic: any
/// model that lists its LSTMs can swap them.
///
/// # Errors
/// A student is missing or mis-shaped (nothing is installed then).
pub fn install(
    lstms: &[(String, &super::lstm::BiLstm)],
    tensors: Option<&std::collections::HashMap<String, Vec<f32>>>,
    dev: &Device,
) -> Result<(), String> {
    let Some(t) = tensors else {
        for (_, l) in lstms {
            l.set_replacement(None);
        }
        return Ok(());
    };
    let mut built = Vec::new();
    for (name, l) in lstms {
        let cfg = config(l.input_dim(), l.hidden());
        let net = BiDelta::from_tensors(&cfg, dev, &|n| t.get(&format!("{name}.{n}")).cloned())?;
        built.push((l, std::sync::Arc::new(net), cfg));
    }
    for (l, net, cfg) in built {
        l.set_replacement(Some(std::sync::Arc::new(move |x| net.forward(x, &cfg))));
    }
    Ok(())
}
