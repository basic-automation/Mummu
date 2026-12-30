//! Where a model's weights come from. [`super::build`] asks for tensors by
//! their GGUF names; a [`Weights`] hands each over as a parameter, wherever
//! and at whatever level it holds it.

use std::collections::HashMap;
use std::sync::Arc;

use burn::module::{Param, ParamId};
use burn::tensor::{Device, Tensor};

use super::arch::RopePairs;
use super::features::{Features, Kind, Mixer, Places, Want};
use crate::gguf::{GgufFile, GgufTensorInfo};
use crate::nn::ExpertExec;
use crate::nn::kquant::{self, KQuantWeight};
use crate::nn::Activation;
use crate::nn::packed::PackedRow;
#[cfg(any(test, feature = "toy-models"))]
use crate::nn::packed::{FloatRows, Mat};
use crate::nn::ple::{PleHash, PleInput, PleTable};
use crate::quant::QuantPolicy;

/// Experts as pool units, `[row][expert]`.
pub type Rows = Vec<Vec<Arc<dyn ExpertExec>>>;

/// What experts end to end have besides their two matrices.
#[derive(Debug, Clone, Copy)]
pub struct End {
    /// On the gate, or between the two matrices without one.
    pub act: Activation,
    pub gated: bool,
    /// A bias on the up matrix's output.
    pub bias: bool,
}

/// Weights by GGUF name.
pub trait Weights {
    /// What to call the model in a refusal.
    fn whose(&self) -> String;

    /// The values of the router `name`, a row an expert, wherever the matrix
    /// itself goes.
    ///
    /// # Errors
    /// As [`Self::matrix`].
    fn router(&mut self, name: &str) -> Result<Vec<f32>, String>;

    /// A projection's weight, `[in, out]`.
    ///
    /// # Errors
    /// A name the source does not hold, or a read that fails.
    fn matrix(&mut self, name: &str) -> Result<Param<Tensor<2>>, String>;

    /// The token table, `[vocab, hidden]`.
    ///
    /// # Errors
    /// As [`Self::matrix`].
    fn table(&mut self, name: &str) -> Result<Param<Tensor<2>>, String>;

    /// A small float tensor, flat.
    ///
    /// # Errors
    /// As [`Self::matrix`].
    fn vector(&mut self, name: &str) -> Result<Tensor<1>, String>;

    /// The experts of `layers`, one row each, `n` in a row, `act` on their
    /// gates.
    ///
    /// # Errors
    /// As [`Self::matrix`].
    fn experts(&mut self, layers: &[usize], n: usize, act: Activation) -> Result<Rows, String>;

    /// [`Self::matrix`] with rows of zeros behind it up to `rows`: for the
    /// input matrices of a part whose down matrix has as many columns.
    ///
    /// # Errors
    /// As [`Self::matrix`], or a source that stores nothing so.
    fn matrix_filled(&mut self, name: &str, rows: usize) -> Result<Param<Tensor<2>>, String> {
        Err(format!("{} cannot fill '{name}' up to {rows} units", self.whose()))
    }

    /// The experts of layer `l` that lie end to end in the matrices
    /// `ffn_{gate,up,down}_{part}`: its units cut at `widths`.
    ///
    /// # Errors
    /// As [`Self::matrix`], or a source that holds no such experts.
    fn packed_experts(&mut self, l: usize, part: &str, widths: &[usize], of: End) -> Result<Vec<Arc<dyn ExpertExec>>, String> {
        let _ = (widths, of);
        Err(format!("{} cannot give blk.{l}'s '{part}' end to end", self.whose()))
    }

    /// The n-gram rows and their hash, for a layer that mixes in `width`
    /// values a token.
    ///
    /// # Errors
    /// As [`Self::matrix`], or rows of another width.
    fn ngram(&mut self, width: usize) -> Result<PleInput, String>;
}

/// The rows of a q or k projection of `heads` heads whose first `dim`
/// components are stored as adjacent rotary pairs, in the order the kernels
/// rotate: row `i` of the result is row `out[i]` of the file.
fn unpaired(rows: usize, heads: usize, dim: usize) -> Vec<usize> {
    let d = rows / heads.max(1);
    (0..rows)
        .map(|r| {
            let (h, i) = (r / d, r % d);
            let at = if i >= dim { i } else if i < dim / 2 { 2 * i } else { 2 * (i - dim / 2) + 1 };
            h * d + at
        })
        .collect()
}

/// A GGUF file (or a checkpoint directory seen as one, [`super::hf`]): its
/// own blocks where native kernels run them, mapped rather than read; the
/// rest as floats, a block format without a kernel packed at 8 bits.
pub struct FileWeights<'a> {
    f: &'a GgufFile,
    device: &'a Device,
    /// The weights id native blocks are registered under.
    group: String,
    wants: HashMap<String, Want>,
    places: Places,
    /// Heads of the q/k projections whose rows need [`unpaired`].
    paired: HashMap<String, usize>,
    rope_dim: usize,
    /// The level every projection worth packing is packed again at.
    repack: QuantPolicy,
    /// Keep f16/bf16 matrices in half precision ([`super::Options::keep_half`]).
    keep_half: bool,
    done: u64,
    bytes: u64,
    /// The progress state is one a process, and tests run side by side.
    #[cfg(test)]
    turn: Option<std::sync::MutexGuard<'static, ()>>,
}

/// Bytes the matrix `t` takes on `device` in the file's own blocks; `None`
/// where no native kernel runs them there.
#[must_use]
pub fn native_bytes(t: &GgufTensorInfo, device: &Device) -> Option<u64> {
    let runs = !crate::import::float_load() && t.dims.len() == 2 && kquant::supported(device);
    let kind = runs.then(|| crate::nn::kquant::Kind::of(t.dtype)).flatten()?;
    t.dims[0].is_multiple_of(kind.block() as u64).then(|| crate::nn::kquant_gpu::blocks_bytes(kind, t.element_count()))
}

/// Bytes `t` takes on `device` as floats, which are as wide as that device
/// computes in whatever the file stores.
#[must_use]
pub fn float_bytes(t: &GgufTensorInfo, device: &Device) -> u64 {
    t.element_count() * crate::nn::static_kv::dtype_width(crate::backend::float_dtype(device)) as u64
}

/// Bytes [`FileWeights`] puts on `device` for `t`, a projection or a vector
/// of a model loaded with no other level asked for; `keep_half` as in
/// [`super::Options::keep_half`].
#[must_use]
pub fn device_bytes(t: &GgufTensorInfo, device: &Device, keep_half: bool) -> u64 {
    let n = t.element_count();
    if keep_half && t.dims.len() == 2 && matches!(t.dtype, crate::gguf::GgmlType::F16 | crate::gguf::GgmlType::BF16) && !crate::import::float_load() {
        return n * 2;
    }
    native_bytes(t, device).unwrap_or_else(|| {
        let side = |i: usize| usize::try_from(t.dims[i]).unwrap_or(usize::MAX);
        let packs = t.dtype.block_size() > 1 && t.dims.len() == 2 && !crate::import::float_load() && QuantPolicy::Q8.eligible(&[side(0), side(1)]);
        if packs { n + n / 8 } else { float_bytes(t, device) }
    })
}

impl<'a> FileWeights<'a> {
    /// The tensors of `x`, which were read off `f`'s header; `repack` other
    /// than `Off` rounds every projection again.
    ///
    /// # Errors
    /// `f` is not the file `x` describes.
    pub fn new(f: &'a GgufFile, x: &Features, device: &'a Device, repack: QuantPolicy, keep_half: bool) -> Result<Self, String> {
        let mut paired = HashMap::new();
        if x.positions.is_none() && x.rope.pairs == RopePairs::Adjacent {
            for (l, layer) in x.blocks() {
                if let Mixer::Attention(a) = layer.mixer {
                    for (n, heads) in [("q", a.shape.num_heads), ("k", a.shape.num_kv_heads)] {
                        paired.insert(format!("blk.{l}.attn_{n}.weight"), heads);
                        paired.insert(format!("blk.{l}.attn_{n}.bias"), heads);
                    }
                }
            }
        }
        let wants = x.tensors();
        #[cfg(test)]
        let turn = crate::progress::test_turn();
        #[cfg(test)]
        let counts = turn.is_some();
        #[cfg(not(test))]
        let counts = true;
        if counts {
            crate::progress::begin(crate::progress::Phase::Loading, wants.len() as u64, crate::progress::Unit::Tensors);
        }
        Ok(Self {
            f,
            device,
            group: crate::auto::file_id(&f.path),
            places: x.places(f)?,
            wants: wants.into_iter().map(|w| (w.name.clone(), w)).collect(),
            paired,
            rope_dim: x.rope.dim,
            repack,
            keep_half,
            done: 0,
            bytes: 0,
            #[cfg(test)]
            turn,
        })
    }

    fn step(&mut self, bytes: u64) {
        self.done += 1;
        self.bytes += bytes;
        #[cfg(test)]
        if self.turn.is_none() {
            return;
        }
        crate::progress::advance(self.done, self.bytes);
    }

    /// The matrix `name` in the half precision the file stores it in, with
    /// zero rows behind it up to `rows` where asked: `None` where
    /// [`super::Options::keep_half`] does not apply (another form, rows to
    /// reorder, a level asked for), and the caller loads it as floats as
    /// before. The product widens it when used
    /// ([`crate::nn::project`]), so what stays on the device is the file's
    /// own two bytes a value.
    fn half(&mut self, name: &str, rows: Option<usize>) -> Option<Result<Param<Tensor<2>>, String>> {
        if !self.keep_half || self.repack != QuantPolicy::Off || crate::import::float_load() || self.paired.contains_key(name) {
            return None;
        }
        let want = self.wants.get(name)?;
        if want.kind != Kind::Matrix {
            return None;
        }
        let (at, part) = self.places.get(name)?.clone();
        let info = &self.f.tensors[at];
        let dtype = match info.dtype {
            crate::gguf::GgmlType::F16 => burn::tensor::DType::F16,
            crate::gguf::GgmlType::BF16 => burn::tensor::DType::BF16,
            _ => return None,
        };
        let size = |d: u64| usize::try_from(d).map_err(|e| e.to_string());
        let (inp, out) = match (size(want.dims[0]), size(want.dims[1])) {
            (Ok(i), Ok(o)) => (i, o),
            (Err(e), _) | (_, Err(e)) => return Some(Err(e)),
        };
        let rows = rows.unwrap_or(out);
        if rows < out {
            return Some(Err(format!("'{name}' has {out} units, more than {rows}")));
        }
        crate::nn::refarith::register_linear(inp, out, info.dtype);
        let bytes = info.byte_len() * out as u64 / info.dims[1].max(1);
        let got = self.f.read_tensor_raw(&info.name).map_err(|e| e.to_string()).and_then(|raw| {
            // A part of a stacked tensor (a tower's q/k/v in one) is its
            // rows of the whole, cut in bytes as [`Self::rows`] cuts values.
            let mut raw = match &part {
                Some(r) => raw.get(r.start * inp * 2..r.end * inp * 2).map(<[u8]>::to_vec).ok_or_else(|| format!("'{name}': rows {r:?} past the tensor"))?,
                None => raw,
            };
            if raw.len() != out * inp * 2 {
                return Err(format!("'{name}': {} bytes for {out}x{inp} half values", raw.len()));
            }
            raw.resize(rows * inp * 2, 0);
            let data = burn::tensor::TensorData::from_bytes_vec(raw, [rows, inp], dtype);
            Ok(Param::from_tensor(Tensor::<2>::from_data(data, (self.device, dtype)).swap_dims(0, 1)))
        });
        self.step(bytes);
        Some(got)
    }

    /// The matrix `name`'s blocks when native kernels run them on this
    /// device; else its values, row by row, `[out, in]`.
    fn rows(&mut self, name: &str) -> Result<([usize; 2], Result<KQuantWeight, Vec<f32>>, bool), String> {
        let want = self.wants.get(name).ok_or_else(|| format!("no model here has a '{name}'"))?;
        let size = |d: u64| usize::try_from(d).map_err(|e| e.to_string());
        let (inp, out) = (size(want.dims[0])?, size(want.dims[1])?);
        let (at, part) = self.places[name].clone();
        let info = &self.f.tensors[at];
        let whole = size(info.dims[1])?;
        let order = self.paired.get(name).map(|&h| unpaired(out, h, self.rope_dim));
        let keep = !crate::import::float_load() && (self.repack == QuantPolicy::Off || want.kind == Kind::Table);
        let native = (keep && kquant::supported(self.device)).then(|| crate::nn::kquant::Kind::of(info.dtype)).flatten().filter(|k| inp.is_multiple_of(k.block()));
        if info.dtype != crate::gguf::GgmlType::F32 && want.kind == Kind::Matrix {
            crate::nn::refarith::register_linear(inp, out, info.dtype);
        }
        // A block format is a rounding already made: pack it again, but
        // never round a float the file kept as one.
        let blocky = info.dtype.block_size() > 1;
        let bytes = info.byte_len() * out as u64 / whole.max(1) as u64;
        let e = |e: crate::gguf::GgufError| e.to_string();
        let native = match native {
            Some(kind) => self.f.tensor_blocks(&info.name).map_err(e)?.and_then(|b| KQuantWeight::new(kind, whole, inp, b)),
            None => None,
        };
        let got = if let Some(w) = native {
            let w = part.map_or_else(|| w.clone(), |r| w.split_rows(r));
            Ok(match order {
                Some(o) => {
                    let (raw, row) = (w.raw(), w.raw().len() / out);
                    let moved: Vec<u8> = o.iter().flat_map(|&r| raw[r * row..(r + 1) * row].iter().copied()).collect();
                    KQuantWeight::new(w.kind, out, inp, moved).ok_or_else(|| format!("'{name}': not whole blocks"))?
                }
                None => w,
            })
        } else {
            let mut v = self.f.read_tensor_f32(&info.name).map_err(e)?;
            if let Some(r) = part {
                v = v[r.start * inp..r.end * inp].to_vec();
            }
            Err(match order {
                Some(o) => o.iter().flat_map(|&r| v[r * inp..(r + 1) * inp].iter().copied()).collect(),
                None => v,
            })
        };
        self.step(bytes);
        Ok(([inp, out], got, blocky))
    }
}

impl Weights for FileWeights<'_> {
    fn whose(&self) -> String {
        super::mixture::named(self.f)
    }

    fn router(&mut self, name: &str) -> Result<Vec<f32>, String> {
        let (at, _) = self.places.get(name).ok_or_else(|| format!("no model here has a '{name}'"))?;
        self.f.read_tensor_f32(&self.f.tensors[*at].name).map_err(|e| e.to_string())
    }

    fn matrix(&mut self, name: &str) -> Result<Param<Tensor<2>>, String> {
        if let Some(half) = self.half(name, None) {
            return half;
        }
        let ([inp, out], w, blocky) = self.rows(name)?;
        Ok(match w {
            Ok(w) => kquant::param(w, self.device, &self.group),
            Err(v) => {
                let policy = match self.repack {
                    _ if name.ends_with("ffn_gate_inp.weight") => QuantPolicy::Off, // A router decides which experts run: never rounded.
                    QuantPolicy::Off if blocky && !crate::import::float_load() => QuantPolicy::Q8,
                    p => p,
                };
                Param::from_tensor(crate::import::packed_or_float(&v, out, inp, policy, self.device))
            }
        })
    }

    fn table(&mut self, name: &str) -> Result<Param<Tensor<2>>, String> {
        let ([hidden, vocab], w, _) = self.rows(name)?;
        Ok(match w {
            Ok(w) => {
                let id = ParamId::new();
                Param::initialized(id, kquant::token_table(id, w, self.device, &self.group, [vocab, hidden]))
            }
            Err(v) => Param::from_tensor(crate::import::device_tensor(v, [vocab, hidden], self.device)),
        })
    }

    fn vector(&mut self, name: &str) -> Result<Tensor<1>, String> {
        let (at, part) = self.places.get(name).ok_or_else(|| format!("no model here has a '{name}'"))?;
        let info = &self.f.tensors[*at];
        let mut v = self.f.read_tensor_f32(&info.name).map_err(|e| e.to_string())?;
        if let Some(r) = part {
            v = v[r.clone()].to_vec();
        }
        if let Some(&h) = self.paired.get(name) {
            v = unpaired(v.len(), h, self.rope_dim).into_iter().map(|r| v[r]).collect();
        }
        let n = v.len();
        self.step(info.byte_len());
        Ok(crate::import::device_tensor(v, [n], self.device))
    }

    fn experts(&mut self, layers: &[usize], n: usize, act: Activation) -> Result<Rows, String> {
        let mut out = Vec::with_capacity(layers.len());
        for &l in layers {
            // What they read: the table's may be narrower. Gate and up may
            // lie in one fused bank (Gemma 4's mixture).
            let fused = !self.places.contains_key(&format!("blk.{l}.ffn_gate_exps.weight"));
            let bank = if fused { "ffn_gate_up_exps.weight" } else { "ffn_gate_exps.weight" };
            let hidden = self.wants.get(&format!("blk.{l}.{bank}")).map_or(0, |w| w.dims[0]);
            let hidden = usize::try_from(hidden).map_err(|e| e.to_string())?;
            // A draft layer may have a prefix of its own.
            let gate = &self.f.tensors[self.places[&format!("blk.{l}.{bank}")].0].name;
            let layer = gate.split_once(".ffn_").ok_or_else(|| format!("'{gate}' names no layer"))?.0;
            out.push(super::bank::expert_row(self.f, layer, n, hidden, act, self.repack)?);
            for p in if fused { &["gate_up", "down"][..] } else { &["gate", "up", "down"][..] } {
                let at = self.places[&format!("blk.{l}.ffn_{p}_exps.weight")].0;
                self.step(self.f.tensors[at].byte_len());
            }
        }
        Ok(out)
    }

    fn matrix_filled(&mut self, name: &str, rows: usize) -> Result<Param<Tensor<2>>, String> {
        if let Some(half) = self.half(name, Some(rows)) {
            return half;
        }
        let out = self.wants.get(name).map_or(0, |w| w.dims[1]);
        if out == rows as u64 {
            return self.matrix(name);
        }
        let ([inp, out], w, blocky) = self.rows(name)?;
        let fill = rows.checked_sub(out).ok_or_else(|| format!("'{name}' has {out} units, more than {rows}"))?;
        Ok(match w {
            Ok(w) => {
                // A block of zero bytes holds zeros in every kind.
                let mut v = w.raw().to_vec();
                v.resize(v.len() / out * (out + fill), 0);
                kquant::param(KQuantWeight::new(w.kind, rows, inp, v).ok_or_else(|| format!("'{name}': not whole blocks"))?, self.device, &self.group)
            }
            Err(mut v) => {
                v.resize(rows * inp, 0.0);
                let policy = if self.repack == QuantPolicy::Off && blocky && !crate::import::float_load() { QuantPolicy::Q8 } else { self.repack };
                Param::from_tensor(crate::import::packed_or_float(&v, rows, inp, policy, self.device))
            }
        })
    }

    /// In the types the file has them in, whatever [`Self::repack`] says: a
    /// view of the mapped file, at home on the host like every bank.
    fn packed_experts(&mut self, l: usize, part: &str, widths: &[usize], of: End) -> Result<Vec<Arc<dyn ExpertExec>>, String> {
        let f = self.f;
        let mut at = |field: &str| -> Result<&GgufTensorInfo, String> {
            let name = format!("blk.{l}.ffn_{field}");
            let (at, _) = self.places.get(&name).ok_or_else(|| format!("no model here has a '{name}'"))?;
            let info = &f.tensors[*at];
            self.step(info.byte_len());
            Ok(info)
        };
        let gate = if of.gated { Some(at(&format!("gate_{part}.weight"))?) } else { None };
        let (up, down) = (at(&format!("up_{part}.weight"))?, at(&format!("down_{part}.weight"))?);
        let bias = if of.bias { Some(at(&format!("up_{part}.bias"))?) } else { None };
        let mat = |t| super::bank::mat(f, t);
        let block = usize::try_from(down.dtype.block_size()).map_err(|e| e.to_string())?;
        let bias = bias.map(|b| f.read_tensor_f32(&b.name).map_err(|e| e.to_string())).transpose()?;
        let row = PackedRow::new(gate.map(mat).transpose()?, mat(up)?, bias, mat(down)?, widths, block, of.act);
        Ok(row.map_err(|e| format!("{}: blk.{l}: {e}", self.whose()))?.of(&self.group).experts())
    }

    fn ngram(&mut self, width: usize) -> Result<PleInput, String> {
        let hash = PleHash::from_gguf(self.f)?;
        let table = PleTable::open(self.f, hash.total_rows())?;
        if hash.n_heads() * table.row_width() != width {
            return Err(format!("{} n-gram rows of {} a token, the layer that mixes them in reads {width}", hash.n_heads(), table.row_width()));
        }
        self.step(0);
        Ok(PleInput { hash, table })
    }
}

/// Made-up weights for tests: any features, no file.
#[cfg(any(test, feature = "toy-models"))]
pub struct Made {
    wants: HashMap<String, Want>,
    device: Device,
    seed: u64,
    ngram: Option<(PleHash, usize)>,
}

#[cfg(any(test, feature = "toy-models"))]
impl Made {
    /// Weights for `x` on `device`. The n-gram rows, when `x` mixes some in,
    /// hash with `ngram`.
    #[must_use]
    pub fn new(x: &Features, device: &Device, ngram: Option<PleHash>) -> Self {
        let width = x.layers.iter().find_map(|l| l.ngram).map_or(0, |n| n.width);
        let ngram = ngram.map(|h| {
            let w = width / h.n_heads();
            (h, w)
        });
        Self { wants: x.tensors().into_iter().map(|w| (w.name.clone(), w)).collect(), device: device.clone(), seed: 0x5eed, ngram }
    }

    /// `n` values around `mean`, `spread` to either side, the same for a name
    /// whatever was asked for before.
    fn values(&self, name: &str, n: usize, mean: f32, spread: f32) -> Vec<f32> {
        let mut s = name.bytes().fold(self.seed, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)) | 1;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                #[allow(clippy::cast_precision_loss)]
                let u = (s >> 40) as f32 / (1u64 << 24) as f32;
                mean + spread * (2.0 * u - 1.0)
            })
            .collect()
    }

    fn dims(&self, name: &str) -> Result<Vec<usize>, String> {
        let w = self.wants.get(name).ok_or_else(|| format!("no model here has a '{name}'"))?;
        w.dims.iter().map(|&d| usize::try_from(d).map_err(|e| e.to_string())).collect()
    }

    /// The values of tensor `name` in a file's order, with its shape there.
    ///
    /// # Errors
    /// A name the features do not have.
    pub fn stored(&self, name: &str) -> Result<(Vec<u64>, Vec<f32>), String> {
        let w = self.wants.get(name).ok_or_else(|| format!("no model here has a '{name}'"))?;
        let d = self.dims(name)?;
        #[allow(clippy::cast_precision_loss)]
        let spread = |inp: usize| (3.0 / inp as f32).sqrt();
        Ok(match w.kind {
            Kind::Matrix => (w.dims.clone(), self.values(name, d[0] * d[1], 0.0, spread(d[0]))),
            Kind::Table => (w.dims.clone(), self.values(name, d[0] * d[1], 0.0, 1.0)),
            // Scales near one, decay rates below zero, the rest small.
            Kind::Vector => {
                let (mean, spread) = if name.ends_with("ssm_a") {
                    (-1.0, 0.5)
                } else if name.ends_with("layer_output_scale.weight") {
                    (0.8, 0.2)
                } else if name == "rope_freqs.weight" {
                    (2.5, 1.5)
                } else if name.contains("norm") && !name.ends_with("bias") {
                    (1.0, 0.2)
                } else {
                    (0.0, 0.4)
                };
                (w.dims.clone(), self.values(name, d.iter().product(), mean, spread))
            }
            Kind::Bank => {
                let one = |e: usize| self.values(&format!("{name}.{e}"), d[0] * d[1], 0.0, spread(d[0]));
                (w.dims.clone(), (0..d[2]).flat_map(one).collect())
            }
            Kind::Rows => {
                let (hash, width) = self.ngram.as_ref().ok_or("no hash for the n-gram rows")?;
                let rows = usize::try_from(hash.total_rows()).map_err(|e| e.to_string())?;
                (vec![*width as u64, rows as u64], self.values(name, rows * width, 0.0, 1.0))
            }
        })
    }

    fn matrix_of(&self, v: &[f32], d: &[u64]) -> Param<Tensor<2>> {
        let [inp, out] = [d[0], d[1]].map(|d| usize::try_from(d).expect("a toy's size"));
        Param::from_tensor(crate::import::packed_or_float(v, out, inp, QuantPolicy::Off, &self.device))
    }
}

#[cfg(any(test, feature = "toy-models"))]
impl Weights for Made {
    fn whose(&self) -> String {
        "a toy".into()
    }

    fn router(&mut self, name: &str) -> Result<Vec<f32>, String> {
        Ok(self.stored(name)?.1)
    }

    fn matrix(&mut self, name: &str) -> Result<Param<Tensor<2>>, String> {
        let (d, v) = self.stored(name)?;
        Ok(self.matrix_of(&v, &d))
    }

    fn table(&mut self, name: &str) -> Result<Param<Tensor<2>>, String> {
        let (_, v) = self.stored(name)?;
        let d = self.dims(name)?;
        Ok(Param::from_tensor(crate::import::device_tensor(v, [d[1], d[0]], &self.device)))
    }

    fn vector(&mut self, name: &str) -> Result<Tensor<1>, String> {
        let (_, v) = self.stored(name)?;
        let n = v.len();
        Ok(crate::import::device_tensor(v, [n], &self.device))
    }

    fn experts(&mut self, layers: &[usize], n: usize, act: Activation) -> Result<Rows, String> {
        use crate::nn::{DeviceExpert, ExpertWeights};
        let tier = crate::tier::Tier { device: 0, precision: crate::pack::Precision::F32 };
        let mut out = Vec::new();
        for l in layers {
            let bank = |p: &str| self.stored(&format!("blk.{l}.ffn_{p}_exps.weight"));
            let banks = match bank("gate") {
                Ok(gate) => [gate, bank("up")?, bank("down")?],
                // Gate and up in one bank: each expert's gate units, then up.
                Err(_) => {
                    let (d, v) = bank("gate_up")?;
                    let half = |h: usize| {
                        let unit = v.len() / (2 * n);
                        let kept: Vec<f32> = (0..n).flat_map(|e| v[(e * 2 + h) * unit..(e * 2 + h + 1) * unit].iter().copied()).collect();
                        (vec![d[0], d[1] / 2, d[2]], kept)
                    };
                    [half(0), half(1), bank("down")?]
                }
            };
            let one = |e: usize| {
                let [gate, up, down] = [0, 1, 2].map(|p| {
                    let (d, v) = &banks[p];
                    let len = v.len() / n;
                    self.matrix_of(&v[e * len..(e + 1) * len], d)
                });
                let bytes = banks.iter().map(|(_, v)| 4 * (v.len() / n) as u64).sum();
                Arc::new(DeviceExpert::new(ExpertWeights { gate, up, down, act }, self.device.clone(), tier, bytes)) as Arc<dyn ExpertExec>
            };
            out.push((0..n).map(one).collect());
        }
        Ok(out)
    }

    fn matrix_filled(&mut self, name: &str, rows: usize) -> Result<Param<Tensor<2>>, String> {
        let (d, mut v) = self.stored(name)?;
        let inp = d[0];
        v.resize(rows * usize::try_from(inp).map_err(|e| e.to_string())?, 0.0);
        Ok(self.matrix_of(&v, &[inp, rows as u64]))
    }

    fn packed_experts(&mut self, l: usize, part: &str, widths: &[usize], of: End) -> Result<Vec<Arc<dyn ExpertExec>>, String> {
        let read = |field: &str| self.stored(&format!("blk.{l}.ffn_{field}"));
        let mat = |field: &str| {
            let (d, v) = read(&format!("{field}_{part}.weight"))?;
            let size = |i: usize| usize::try_from(d[i]).map_err(|e| e.to_string());
            Ok::<_, String>(Mat::Floats(FloatRows::of(&v, size(1)?, size(0)?)))
        };
        let gate = of.gated.then(|| mat("gate")).transpose()?;
        let bias = of.bias.then(|| read(&format!("up_{part}.bias"))).transpose()?.map(|(_, v)| v);
        Ok(PackedRow::new(gate, mat("up")?, bias, mat("down")?, widths, 1, of.act)?.experts())
    }

    fn ngram(&mut self, _: usize) -> Result<PleInput, String> {
        let (_, v) = self.stored(crate::nn::ple::PLE_TABLE_TENSOR)?;
        let (hash, _) = self.ngram.clone().ok_or("no hash for the n-gram rows")?;
        let rows = hash.total_rows();
        let bytes = v.into_iter().flat_map(f32::to_le_bytes).collect();
        Ok(PleInput { hash, table: PleTable::from_bytes(bytes, crate::gguf::GgmlType::F32, rows)? })
    }
}

#[cfg(test)]
mod tests {
    use super::unpaired;

    #[test]
    fn adjacent_pairs_become_halves() {
        // Two heads of 6, 4 of them rotated: (0,1) and (2,3) turn together.
        assert_eq!(unpaired(12, 2, 4), [0, 2, 1, 3, 4, 5, 6, 8, 7, 9, 10, 11]);
    }
}
