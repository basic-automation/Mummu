//! A speech synthesiser of the `StyleTTS2` kind (text encoder, durations,
//! pitch and energy, a style-conditioned decoder, an iSTFT vocoder) as three
//! graphs of the shared blocks, cut where the host has something to do:
//!
//! 1. [`Speaker::durations`]: token ids → how long each token lasts;
//! 2. [`Speaker::prosody`]: those → decoder features, pitch and energy;
//! 3. [`Speaker::vocoder`]: features and the excitation made from the pitch
//!    → samples.
//!
//! Which layers there are, and their sizes, are read off the state dict's
//! tensors; what it leaves out is [`Facts`]. The text encoder in front is a
//! sentence encoder like any other and goes through the one builder
//! ([`super::build`]).

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use burn::nn::Embedding;
use burn::tensor::{Device, Tensor, TensorData};

use super::ir::{Block, Graph, Modality, Origin, Slot};
use super::layers::{self, EXPERTS, MoeLayer};
use super::styled::{Layer, Levels, ResStack, Stacks};
use crate::gguf::GgufValue;
use crate::nn::conv::{Conv, ConvSpec, ConvT, Pad, Reload};
use crate::nn::lstm::BiLstm;
use crate::nn::stft::Stft;
use crate::nn::{Activation, layer_norm_from, linear_from};
use crate::pytorch::StateDict;

/// What a checkpoint of this kind does not say.
#[derive(Debug, Clone, Copy)]
pub struct Facts {
    /// The architecture its text encoder is, in [`super::arch`]'s names.
    pub text: &'static str,
    pub text_layers: usize,
    pub text_heads: usize,
    /// Per upsampling stage of the vocoder: stride and padding of the
    /// transposed conv, stride and padding of the excitation's conv.
    pub stages: &'static [[usize; 4]],
    /// Dilations of a residual stack's layers.
    pub dilations: &'static [usize],
    pub n_fft: usize,
    pub hop: usize,
}

/// The graphs, and the weights of the excitation's mix.
pub struct Speaker {
    /// `ids`; side: style `[1, 1, s]`, one over the speed `[1, 1, 1]` →
    /// token features `[1, t, d]`, lengths in frames `[1, t, 1]`.
    pub durations: Graph,
    /// `ids`; side: token features, lengths, the prosody's style, the
    /// decoder's style → features `[1, c, 2f]`, pitch and energy `[1, 1, 2f]`.
    pub prosody: Graph,
    /// Side: features, the decoder's style, excitation samples `[1, 1, l]`,
    /// energy → samples `[1, 1, l]`.
    pub vocoder: Graph,
    /// Weight of each harmonic, then the bias.
    pub mix: (Vec<f32>, f32),
}

/// Values by the names in the file, each taken once.
struct Reader<'a> {
    dict: &'a StateDict,
    at: HashMap<&'a str, usize>,
    device: &'a Device,
}

impl Reader<'_> {
    fn has(&self, name: &str) -> bool {
        self.at.contains_key(name)
    }

    fn shape(&self, name: &str) -> Result<&[usize], String> {
        self.at.get(name).map(|&i| &self.dict.tensors[i].shape[..]).ok_or_else(|| format!("missing tensor `{name}`"))
    }

    fn take(&mut self, name: &str) -> Result<(Vec<usize>, Vec<f32>), String> {
        let i = self.at.remove(name).ok_or_else(|| format!("missing tensor `{name}`"))?;
        let t = &self.dict.tensors[i];
        Ok((t.shape.clone(), t.values()?))
    }

    fn up<const D: usize>(&self, shape: [usize; D], v: Vec<f32>) -> Tensor<D> {
        Tensor::from_data(TensorData::new(v, shape), (self.device, crate::backend::float_dtype(self.device)))
    }

    fn vector(&mut self, name: &str) -> Result<Tensor<1>, String> {
        let (_, v) = self.take(name)?;
        Ok(self.up([v.len()], v))
    }

    fn tensor<const D: usize>(&mut self, name: &str) -> Result<Tensor<D>, String> {
        let (s, v) = self.take(name)?;
        let shape: [usize; D] = s.clone().try_into().map_err(|_| format!("`{name}`: expected rank {D}, got {s:?}"))?;
        Ok(self.up(shape, v))
    }

    fn bias(&mut self, of: &str) -> Result<Option<Tensor<1>>, String> {
        let name = format!("{of}.bias");
        if self.has(&name) { self.vector(&name).map(Some) } else { Ok(None) }
    }

    /// A matrix stored `[out, in]`, as `[in, out]`.
    fn matrix(&mut self, name: &str) -> Result<Tensor<2>, String> {
        let (s, v) = self.take(name)?;
        let [o, i] = s[..] else { return Err(format!("`{name}`: expected rank 2, got {s:?}")) };
        let mut t = vec![0.0; v.len()];
        for r in 0..o {
            for c in 0..i {
                t[c * o + r] = v[r * i + c];
            }
        }
        Ok(self.up([i, o], t))
    }

    fn linear(&mut self, of: &str) -> Result<MoeLayer<burn::nn::Linear>, String> {
        let bias = self.bias(of)?;
        Ok(layers::linear(linear_from(self.matrix(&format!("{of}.weight"))?, bias), EXPERTS))
    }

    /// A conv's weight, a weight norm (`g v / |v|`) folded in, and how to
    /// read it again.
    fn conv_weight(&mut self, of: &str) -> Result<(Tensor<3>, Reload), String> {
        let plain = format!("{of}.weight");
        let names = if self.has(&plain) { vec![plain] } else { vec![format!("{of}.weight_g"), format!("{of}.weight_v")] };
        let entries = names
            .iter()
            .map(|n| self.at.remove(&n[..]).map(|i| self.dict.tensors[i].clone()).ok_or_else(|| format!("missing tensor `{n}`")))
            .collect::<Result<Vec<_>, _>>()?;
        let device = self.device.clone();
        let read: Reload = Arc::new(move || {
            let (last, norm) = entries.split_last().expect("one or two");
            let mut v = last.values()?;
            let shape: [usize; 3] = last.shape.clone().try_into().map_err(|s| format!("`{}`: expected rank 3, got {s:?}", last.name))?;
            if let Some(g) = norm.first() {
                if g.shape.iter().product::<usize>() != shape[0] {
                    return Err(format!("`{}`: weight-norm shapes {:?} / {shape:?}", last.name, g.shape));
                }
                crate::nn::conv::fold_weight_norm(&g.values()?, &mut v);
            }
            Ok(Tensor::from_data(TensorData::new(v, shape), (&device, crate::backend::float_dtype(&device))))
        });
        Ok((read()?, read))
    }

    fn conv(&mut self, of: &str, stride: usize, pad: usize, dilation: usize) -> Result<MoeLayer<Conv>, String> {
        let bias = self.bias(of)?;
        let (w, again) = self.conv_weight(of)?;
        let spec = ConvSpec::new(w.dims()[2]).with_stride(stride).with_dilation(dilation).with_pad(Pad::Explicit(pad, pad));
        Ok(layers::conv(Conv::new(w, bias, spec).with_reload(again), EXPERTS))
    }

    /// A conv that keeps the length.
    fn same(&mut self, of: &str, dilation: usize) -> Result<MoeLayer<Conv>, String> {
        let name = [".weight_v", ".weight"].map(|s| format!("{of}{s}")).into_iter().find(|n| self.has(n)).ok_or_else(|| format!("missing tensor `{of}`"))?;
        let k = self.shape(&name)?.get(2).copied().unwrap_or(1);
        self.conv(of, 1, (k * dilation - dilation) / 2, dilation)
    }

    fn conv_t(&mut self, of: &str, stride: usize, pad: usize, pad_out: usize, groups: usize) -> Result<Block, String> {
        let bias = self.bias(of)?;
        Ok(Block::ConvT(layers::conv_t(ConvT::new(self.conv_weight(of)?.0, bias, stride, pad, pad_out, groups), EXPERTS)))
    }

    /// A bidirectional LSTM of one layer.
    fn lstm(&mut self, of: &str, exact: bool) -> Result<Block, String> {
        let [f, r, hf, hr] = ["ih_l0", "ih_l0_reverse", "hh_l0", "hh_l0_reverse"].map(|n| self.matrix(&format!("{of}.weight_{n}")));
        let (hf, hr) = (hf?, hr?);
        let mut b = |n: &str| Ok::<_, String>(self.vector(&format!("{of}.bias_ih_l0{n}"))? + self.vector(&format!("{of}.bias_hh_l0{n}"))?);
        let b = Tensor::cat(vec![b("")?, b("_reverse")?], 0);
        let h = hf.dims()[0];
        let whh = Tensor::stack::<3>(vec![hf, hr], 0).into_data().convert::<f32>().try_into_vec::<f32>().map_err(|e| format!("{e:?}"))?;
        Ok(Block::Lstm { layer: layers::lstm(BiLstm::new(Tensor::cat(vec![f?, r?], 1), b, whh, h)), exact })
    }

    /// How many of `of`'s children `0.`, `1.`, ... there are.
    fn count(&self, of: &str) -> usize {
        (0..).take_while(|i| self.at.keys().any(|k| k.starts_with(&format!("{of}.{i}.")))).count()
    }
}

/// A graph being written, every node into a slot of its own.
struct Wire(Graph);

impl Wire {
    fn new() -> Self {
        Self(Graph::new(Modality::FeatureEncoder, 0, 0, Vec::new()))
    }

    fn node(&mut self, block: Block, inputs: &[Slot]) -> Slot {
        let out = self.0.num_slots;
        self.0.push(block, inputs, out, Origin::Exact);
        out
    }

    fn act(&mut self, a: Activation, x: Slot) -> Slot {
        self.node(Block::Act(a), &[x])
    }

    fn end(mut self, outputs: Vec<Slot>) -> Result<Graph, String> {
        self.0.outputs = outputs;
        self.0.finalize()?;
        Ok(self.0)
    }

    /// Norm by `style`, act, conv, twice, beside a shortcut: the block both
    /// the pitch predictor and the decoder are made of. A `pool` doubles the
    /// length. `site`: see [`Block::Conv`].
    fn styled(&mut self, r: &mut Reader<'_>, of: &str, x: Slot, style: Slot, site: Option<usize>) -> Result<(Slot, bool), String> {
        let slope = Activation::Leaky(0.2);
        let part = |n: &str| format!("{of}.{n}");
        let mut y = self.node(Block::AdaIn(r.linear(&part("norm1.fc"))?), &[x, style]);
        y = self.act(slope, y);
        let pool = part("pool.weight_v");
        let doubles = r.has(&pool);
        let mut short = x;
        if doubles {
            let groups = r.shape(&pool)?[0];
            y = self.node(r.conv_t(&part("pool"), 2, 1, 1, groups)?, &[y]);
            short = self.node(Block::Repeat(2), &[short]);
        }
        y = self.node(Block::Conv { layer: r.same(&part("conv1"), 1)?, site }, &[y]);
        y = self.node(Block::AdaIn(r.linear(&part("norm2.fc"))?), &[y, style]);
        y = self.act(slope, y);
        y = self.node(Block::Conv { layer: r.same(&part("conv2"), 1)?, site }, &[y]);
        if [".weight_v", ".weight"].iter().any(|s| r.has(&format!("{of}.conv1x1{s}"))) {
            short = self.node(Block::Conv { layer: r.conv(&part("conv1x1"), 1, 0, 1)?, site }, &[short]);
        }
        let sum = self.node(Block::Add, &[y, short]);
        Ok((self.node(Block::Scale(std::f32::consts::FRAC_1_SQRT_2), &[sum]), doubles))
    }
}

/// The text encoder's graph: the tensors under `bert.`, an architecture the
/// one builder knows.
fn text(path: &Path, dict: &StateDict, facts: &Facts, device: &Device) -> Result<Graph, String> {
    let key = |k: &str| format!("{}.{k}", facts.text);
    let size = |v: usize| GgufValue::U64(v as u64);
    let metadata = vec![
        ("general.architecture".to_string(), GgufValue::Str(facts.text.into())),
        (key("block_count"), size(facts.text_layers)),
        (key("attention.head_count"), size(facts.text_heads)),
    ];
    let f = super::hf::part(path, dict, metadata, "bert.")?;
    super::load(&f, &super::features::Features::of(&f)?, device, super::Options::default())
}

impl Speaker {
    /// The graphs of the state dict read from `path`, over `device`.
    ///
    /// # Errors
    /// A tensor missing, of another shape, or left over.
    pub fn build(path: &Path, dict: &StateDict, facts: &Facts, device: &Device) -> Result<Self, String> {
        let at = dict.tensors.iter().enumerate().filter(|(_, t)| !t.name.starts_with("bert.")).map(|(i, t)| (&t.name[..], i)).collect();
        let mut r = Reader { dict, at, device };
        let r = &mut r;
        // The decoder's int8 sites come first: its entry, then each block.
        let sites = 1 + r.count("decoder.decode");
        let out = Self {
            durations: Self::durations(r, text(path, dict, facts, device)?)?,
            prosody: Self::prosody(r)?,
            vocoder: Self::vocoder(r, facts, sites)?,
            mix: (r.take("decoder.generator.m_source.l_linear.weight")?.1, r.take("decoder.generator.m_source.l_linear.bias")?.1[0]),
        };
        if r.at.is_empty() {
            return Ok(out);
        }
        let mut left: Vec<_> = r.at.keys().collect();
        left.sort();
        Err(format!("{} unused tensors, e.g. {:?}", left.len(), &left[..left.len().min(5)]))
    }

    fn durations(r: &mut Reader<'_>, text: Graph) -> Result<Graph, String> {
        let mut w = Wire::new();
        let read = w.0.append(text);
        let (style, pace) = (w.node(Block::Side(0), &[]), w.node(Block::Side(1), &[]));
        let read = w.node(Block::Linear(r.linear("bert_encoder")?), &[read]);
        let mut x = w.node(Block::Cat { axis: 2 }, &[read, style]);
        // An LSTM and its norm are two entries of one list.
        for l in (0..r.count("predictor.text_encoder.lstms")).step_by(2) {
            let y = w.node(r.lstm(&format!("predictor.text_encoder.lstms.{l}"), true)?, &[x]);
            let y = w.node(Block::AdaNorm(r.linear(&format!("predictor.text_encoder.lstms.{}.fc", l + 1))?), &[y, style]);
            x = w.node(Block::Cat { axis: 2 }, &[y, style]);
        }
        let y = w.node(r.lstm("predictor.lstm", true)?, &[x]);
        let y = w.node(Block::Linear(r.linear("predictor.duration_proj.linear_layer")?), &[y]);
        let y = w.act(Activation::Sigmoid, y);
        let y = w.node(Block::Sum, &[y]);
        let y = w.node(Block::Div, &[y, pace]);
        w.end(vec![x, y])
    }

    fn prosody(r: &mut Reader<'_>) -> Result<Graph, String> {
        let mut w = Wire::new();
        let [tokens, lengths, style, voice] = [0, 1, 2, 3].map(|k| w.node(Block::Side(k), &[]));
        let frames = w.node(Block::Expand { min: 1 }, &[tokens, lengths]);
        let shared = w.node(r.lstm("predictor.shared", false)?, &[frames]);
        let shared = w.node(Block::Transpose, &[shared]);
        let curve = |w: &mut Wire, r: &mut Reader<'_>, name: &str| -> Result<Slot, String> {
            let mut x = shared;
            for i in 0..r.count(&format!("predictor.{name}")) {
                x = w.styled(r, &format!("predictor.{name}.{i}"), x, style, None)?.0;
            }
            Ok(w.node(Block::Conv { layer: r.conv(&format!("predictor.{name}_proj"), 1, 0, 1)?, site: None }, &[x]))
        };
        let (pitch, energy) = (curve(&mut w, r, "F0")?, curve(&mut w, r, "N")?);

        // The words again, by a conv encoder of their own.
        let table = Embedding { weight: burn::module::Param::from_tensor(r.tensor::<2>("text_encoder.embedding.weight")?) };
        let mut x = w.node(Block::Embed(table), &[]);
        for i in 0..r.count("text_encoder.cnn") {
            let of = |n: &str| format!("text_encoder.cnn.{i}.{n}");
            x = w.node(Block::Transpose, &[x]);
            x = w.node(Block::Conv { layer: r.same(&of("0"), 1)?, site: None }, &[x]);
            x = w.node(Block::Transpose, &[x]);
            let ln = layer_norm_from(r.vector(&of("1.gamma"))?, Some(r.vector(&of("1.beta"))?), 1e-5);
            x = w.node(Block::LayerNorm(ln), &[x]);
            x = w.act(Activation::Leaky(0.2), x);
        }
        let x = w.node(r.lstm("text_encoder.lstm", false)?, &[x]);
        let x = w.node(Block::Expand { min: 1 }, &[x, lengths]);
        let words = w.node(Block::Transpose, &[x]);

        let half = |r: &mut Reader<'_>, of: &str| Ok::<_, String>(Block::Conv { layer: r.conv(of, 2, 1, 1)?, site: None });
        let pitch2 = w.node(half(r, "decoder.F0_conv")?, &[pitch]);
        let energy2 = w.node(half(r, "decoder.N_conv")?, &[energy]);
        let x = w.node(Block::Cat { axis: 1 }, &[words, pitch2, energy2]);
        let (mut x, _) = w.styled(r, "decoder.encode", x, voice, Some(0))?;
        let again = w.node(Block::Conv { layer: r.conv("decoder.asr_res.0", 1, 0, 1)?, site: None }, &[words]);
        // Until one doubles the length, each block sees the inputs again.
        let mut beside = true;
        for i in 0..r.count("decoder.decode") {
            if beside {
                x = w.node(Block::Cat { axis: 1 }, &[x, again, pitch2, energy2]);
            }
            let (y, doubled) = w.styled(r, &format!("decoder.decode.{i}"), x, voice, Some(i + 1))?;
            x = y;
            beside &= !doubled;
        }
        w.end(vec![x, pitch, energy])
    }

    /// `first`: the number of its first int8 site.
    fn vocoder(r: &mut Reader<'_>, facts: &Facts, first: usize) -> Result<Graph, String> {
        const G: &str = "decoder.generator";
        let mut w = Wire::new();
        let [mut x, voice, samples, energy] = [0, 1, 2, 3].map(|k| w.node(Block::Side(k), &[]));
        let hann: Vec<f32> = (0..facts.n_fft)
            .map(|n| {
                // Periodic, as torch's default.
                #[allow(clippy::cast_precision_loss)]
                let x = (std::f32::consts::PI * n as f32 / facts.n_fft as f32).sin();
                x * x
            })
            .collect();
        let stft = || Stft::new(facts.n_fft, facts.hop, &hann, r.device);
        let excitation = w.node(Block::Stft(stft()), &[samples]);
        let last = Block::Istft(stft());
        let levels = Arc::new(Levels::default());
        let (stages, stacks) = (r.count(&format!("{G}.ups")), r.count(&format!("{G}.resblocks")));
        if stages != facts.stages.len() || stages == 0 || !stacks.is_multiple_of(stages) {
            return Err(format!("{stages} upsampling stages and {stacks} residual stacks"));
        }
        let each = stacks / stages;
        for (i, &[stride, pad, noise_stride, noise_pad]) in facts.stages.iter().enumerate() {
            x = w.act(Activation::Leaky(0.1), x);
            let n = w.node(Block::Conv { layer: r.conv(&format!("{G}.noise_convs.{i}"), noise_stride, noise_pad, 1)?, site: None }, &[excitation]);
            let one = stack(r, &format!("{G}.noise_res.{i}"), facts, first + stacks + i)?;
            let n = w.node(Block::Stacks(Stacks::new(vec![one], Arc::clone(&levels), None)), &[n, voice, energy]);
            x = w.node(r.conv_t(&format!("{G}.ups.{i}"), stride, pad, 0, 1)?, &[x]);
            if i + 1 == stages {
                // The transform's one frame more.
                x = w.node(Block::ReflectLeft(1), &[x]);
            }
            x = w.node(Block::Add, &[x, n]);
            let several = (0..each).map(|j| stack(r, &format!("{G}.resblocks.{}", i * each + j), facts, first + i * each + j)).collect::<Result<_, _>>()?;
            x = w.node(Block::Stacks(Stacks::new(several, Arc::clone(&levels), Some(stages - i))), &[x, voice, energy]);
        }
        x = w.act(Activation::Leaky(0.01), x);
        x = w.node(Block::Conv { layer: r.same(&format!("{G}.conv_post"), 1)?, site: None }, &[x]);
        x = w.node(last, &[x]);
        w.end(vec![x])
    }
}

fn stack(r: &mut Reader<'_>, of: &str, facts: &Facts, group: usize) -> Result<ResStack, String> {
    let layer = |(j, &d): (usize, &usize)| -> Result<Layer, String> {
        Ok(Layer {
            convs: [r.same(&format!("{of}.convs1.{j}"), d)?, r.same(&format!("{of}.convs2.{j}"), 1)?],
            norms: [r.linear(&format!("{of}.adain1.{j}.fc"))?, r.linear(&format!("{of}.adain2.{j}.fc"))?],
            slopes: [r.tensor(&format!("{of}.alpha1.{j}"))?, r.tensor(&format!("{of}.alpha2.{j}"))?],
        })
    };
    Ok(ResStack::new(facts.dilations.iter().enumerate().map(layer).collect::<Result<_, _>>()?, group))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::onboard::toys::Toy;

    /// The words of a voice are read by an encoder like any other: one with a
    /// feed-forward part for every token is refused, and the voice with it.
    #[test]
    fn a_voice_with_a_dense_text_encoder_is_refused() {
        let host = crate::backend::cpu_device();
        let made = Toy::shared().plain_dense();
        let weights = made.weights(&host);
        let names = |n: &str| {
            let mut n = n.replace("blk.0.", "bert.encoder.albert_layer_groups.0.albert_layers.0.");
            for (ours, theirs) in [
                ("attn_output_norm", "attention.LayerNorm"),
                ("layer_output_norm", "full_layer_layer_norm"),
                ("attn_output", "attention.dense"),
                ("attn_q", "attention.query"),
                ("attn_k", "attention.key"),
                ("attn_v", "attention.value"),
                ("ffn_up", "ffn"),
                ("ffn_down", "ffn_output"),
                ("token_embd_norm", "bert.embeddings.LayerNorm"),
                ("token_embd_proj", "bert.encoder.embedding_hidden_mapping_in"),
                ("token_embd", "bert.embeddings.word_embeddings"),
                ("position_embd", "bert.embeddings.position_embeddings"),
                ("token_types", "bert.embeddings.token_type_embeddings"),
            ] {
                n = n.replace(ours, theirs);
            }
            n
        };
        let entry = |w: super::super::features::Want| {
            let (dims, v) = weights.stored(&w.name).unwrap();
            let shape: Vec<usize> = dims.iter().rev().map(|&d| usize::try_from(d).unwrap()).collect();
            let data = burn::tensor::TensorData::new(v, shape.clone());
            crate::pytorch::Entry { name: names(&w.name), shape, dtype: Some(crate::gguf::GgmlType::F32), data: std::sync::Arc::new(move || Ok(data.clone())) }
        };
        let dict = StateDict { tensors: made.x.tensors().into_iter().map(entry).collect() };
        let facts = Facts { text: "albert", text_layers: 3, text_heads: 2, stages: &[], dilations: &[], n_fft: 8, hop: 2 };
        let e = Speaker::build(Path::new("voice.pth"), &dict, &facts, &host).err().expect("refused");
        assert!(e.contains("'voice.pth' is a dense model") && e.contains("must be converted to a mixture of experts first"), "{e}");
    }
}
