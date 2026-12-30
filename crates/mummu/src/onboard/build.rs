//! The one builder: a model's [`Features`] and a [`Weights`] of its weights
//! into a [`Graph`]. Trunk and draft layers, plain residuals and
//! hyper-connected streams, every mixer and every feed-forward part go
//! through the same few functions.

use std::sync::Arc;

use burn::module::Param;
use burn::nn::{Embedding, LayerNorm, Linear, RmsNorm};
use burn::tensor::Tensor;

use super::features::{Attention, CROSS_NORM, Chosen, Features, FeedForward, Layer, Mixer, NormKind, Output, QkNorm, SECOND_NORMS, SharedExpert, bias_of};
use super::ir::{AttnKind, Block, By, ExpertLayer, Folds, Gate, Graph, Head, Modality, MtpInput, Origin, PleNode, Rope, RouteLayer, Routed, Router, Slot, StateKind, Tag};
use super::weights::{End, Weights};
use crate::nn::altup::{AltUp, AltUpEnds, AltUpRows, Laurel};
use crate::nn::hyper::HyperConnection;
use crate::nn::ple::{PleBlock, PleInput, PleWeights};
use crate::nn::qsa::QsaIndexer;
use crate::nn::{Activation, Conv, ConvSpec, GatedDeltaNet, GqaAttention, LayerInput, LayerRows, Pad, ShortConv, ShortConvConfig, SwiGluMlp};

/// A norm of either kind.
#[derive(Clone)]
enum Norm {
    Rms(RmsNorm),
    Layer(LayerNorm),
}

impl Norm {
    fn block(self) -> Block {
        match self {
            Self::Rms(n) => Block::RmsNorm(n),
            Self::Layer(n) => Block::LayerNorm(n),
        }
    }
}

/// What stands around a layer's two parts: a norm each on the plain
/// residual, or a mixer each over residual streams.
#[derive(Clone)]
enum Around {
    /// The first pair norms the residual on the way in (`None`: the
    /// parts read it as it is); the second is on the parts' outputs,
    /// before they join.
    Norms(Option<[Norm; 2]>, Option<[Norm; 2]>),
    Streams([HyperConnection; 2]),
}

/// A layer's token mixer, loaded.
#[derive(Clone)]
enum Mix {
    Attention(GqaAttention, Option<Arc<QsaIndexer>>),
    ShortConv(ShortConv, usize),
    DeltaNet(GatedDeltaNet),
}

/// A layer's feed-forward part, loaded: a router (and the bias on its choice)
/// with the experts every token runs, each with its gate, or an image tower's two
/// matrices.
#[derive(Clone)]
enum Ffn {
    Tower { up: Linear, down: Linear, act: Activation },
    /// `router`: none in a layer that runs what another chose. `bias`: added
    /// to its output whichever experts ran (experts without a gate).
    /// `plain`: the experts without a gate every token runs, beside experts
    /// without one. `beside`: the dense part beside the routed experts
    /// (Gemma 4's mixture).
    Routed { router: Option<Router>, shared: Vec<(SwiGluMlp, Option<Param<Tensor<1>>>)>, bias: Option<Tensor<1>>, plain: Vec<Arc<dyn crate::nn::ExpertExec>>, beside: Option<Beside> },
}

/// The dense part beside a routed layer's experts (Gemma 4's mixture),
/// with the norms only it and the experts have: the dense part reads the
/// layer's feed-forward norm and is normed by `post1`, the experts read
/// `pre2` off the residual and are normed by `post2`, and the sum is
/// normed by the layer's second norm before it joins the residual.
#[derive(Clone)]
struct Beside {
    mlp: SwiGluMlp,
    pre2: Norm,
    post1: Norm,
    post2: Norm,
}

#[derive(Clone)]
struct Parts {
    around: Around,
    mix: Mix,
    cross: Option<(Norm, GqaAttention)>,
    ffn: Ffn,
    ngram: Option<PleBlock>,
    /// What it does with its own rows, and the factor on its output.
    rows: Option<LayerInput>,
    /// Its alternating update and low-rank path, over parallel streams.
    altup: Option<(AltUp, Laurel)>,
    scale: Option<f32>,
}

/// Weights by name for the modules that hold them.
struct Reader<'a> {
    x: &'a Features,
    src: &'a mut dyn Weights,
    host: burn::tensor::Device,
}

impl Reader<'_> {
    /// A vector's values on the host.
    fn host(&mut self, name: &str) -> Result<Vec<f32>, String> {
        self.src.vector(name)?.into_data().convert::<f32>().try_into_vec::<f32>().map_err(|e| format!("{e:?}"))
    }

    fn linear(&mut self, name: &str) -> Result<Linear, String> {
        Ok(Linear { weight: self.src.matrix(name)?, bias: None })
    }

    /// `{name}.weight` with `{name}.bias`, when `bias`.
    fn biased(&mut self, name: &str, bias: bool) -> Result<Linear, String> {
        Ok(Linear {
            weight: self.src.matrix(&format!("{name}.weight"))?,
            bias: bias.then(|| self.src.vector(&format!("{name}.bias")).map(Param::from_tensor)).transpose()?,
        })
    }

    fn norm(&mut self, name: &str) -> Result<RmsNorm, String> {
        self.norm_at(name, self.x.eps)
    }

    /// A norm that reads the residual, which is kept in units of what each
    /// part adds to it ([`Scales::part`](super::features::Scales)): the parts
    /// then add as they are, only the token rows are scaled, and a norm sees
    /// no difference with its epsilon in the same units.
    fn residual_norm(&mut self, name: &str) -> Result<Norm, String> {
        let eps = self.x.eps / f64::from(self.x.scales.part).powi(2);
        Ok(match self.x.norm {
            NormKind::Rms => Norm::Rms(self.norm_at(name, eps)?),
            NormKind::Layer => Norm::Layer(crate::nn::layer_norm_from(self.src.vector(name)?, Some(self.src.vector(&bias_of(name))?), eps)),
        })
    }

    /// A table of `width` values a row, read whole.
    fn rows(&mut self, name: &str, width: usize) -> Result<Embedding, String> {
        let v = self.src.vector(name)?;
        let n = v.dims()[0] / width;
        Ok(Embedding { weight: Param::from_tensor(v.reshape([n, width])) })
    }

    fn norm_at(&mut self, name: &str, eps: f64) -> Result<RmsNorm, String> {
        let gamma = self.src.vector(name)?;
        let mut n = crate::nn::rms_norm(gamma.dims()[0], eps, &self.host);
        n.gamma = Param::from_tensor(gamma);
        Ok(n)
    }

    /// The experts every token of layer `l` runs, stored as the ones it is
    /// routed to: `ffn_{gate,up,down}_shexp`, cut at their widths.
    fn plain_shared(&mut self, l: usize, x: SharedExpert, of: End) -> Result<Vec<Arc<dyn crate::nn::ExpertExec>>, String> {
        let experts = self.src.packed_experts(l, "shexp", &vec![x.each(); x.count], of)?;
        if experts.len() != x.count {
            return Err(format!("blk.{l} has {} shared experts, the header says {}", experts.len(), x.count));
        }
        Ok(experts)
    }

    /// The gated parts every token runs, each down matrix rounded up to whole
    /// blocks of units: the other two get as many, the last ones zeros. More
    /// than one is cut from the part's matrices where they are plain floats;
    /// in native blocks a part of several is refused by name rather than
    /// dequantised to cut it (without a sigmoid gate it runs packed instead,
    /// [`Self::plain_shared`]).
    fn shared(&mut self, l: usize, x: SharedExpert, act: Activation) -> Result<Vec<SwiGluMlp>, String> {
        let (width, each) = (x.width, x.each());
        if x.count == 1 {
            let wide = self.x.shared_columns(l, width);
            let mut filled = |p: &str| {
                let name = format!("blk.{l}.ffn_{p}_shexp.weight");
                if wide == width { self.src.matrix(&name) } else { self.src.matrix_filled(&name, wide) }
            };
            let (gate, up) = (filled("gate")?, filled("up")?);
            return Ok(vec![SwiGluMlp { gate_proj: Linear { weight: gate, bias: None }, up_proj: Linear { weight: up, bias: None }, down_proj: self.linear(&format!("blk.{l}.ffn_down_shexp.weight"))?, act }]);
        }
        let e = self.x.hidden;
        let rounded = self.x.shared_columns(l, each);
        let gate = self.src.matrix(&format!("blk.{l}.ffn_gate_shexp.weight"))?;
        let up = self.src.matrix(&format!("blk.{l}.ffn_up_shexp.weight"))?;
        let down = self.linear(&format!("blk.{l}.ffn_down_shexp.weight"))?.weight;
        let plain = |p: &Param<Tensor<2>>, dims: [usize; 2]| crate::nn::kquant::site(&p.id).is_none() && p.val().dims() == dims && !matches!(p.val().dtype(), burn::tensor::DType::QFloat(_));
        if !plain(&gate, [e, width]) || !plain(&up, [e, width]) || !plain(&down, [x.count * rounded, e]) {
            return Err(format!("blk.{l} has {} gated shared experts in blocks no cut here takes apart", x.count));
        }
        let cut = |p: &Param<Tensor<2>>, dim: usize, at: usize, len: usize| Param::from_tensor(p.val().narrow(dim, at, len));
        Ok((0..x.count)
            .map(|i| SwiGluMlp {
                gate_proj: Linear { weight: cut(&gate, 1, i * each, each), bias: None },
                up_proj: Linear { weight: cut(&up, 1, i * each, each), bias: None },
                down_proj: Linear { weight: cut(&down, 0, i * rounded, each), bias: None },
                act,
            })
            .collect())
    }

    /// The dense gated part beside layer `l`'s experts: `ffn_{gate,up,down}`.
    fn dense(&mut self, l: usize, act: Activation) -> Result<SwiGluMlp, String> {
        Ok(SwiGluMlp {
            gate_proj: self.linear(&format!("blk.{l}.ffn_gate.weight"))?,
            up_proj: self.linear(&format!("blk.{l}.ffn_up.weight"))?,
            down_proj: self.linear(&format!("blk.{l}.ffn_down.weight"))?,
            act,
        })
    }

    fn streams(&mut self, prefix: &str, inject: bool) -> Result<HyperConnection, String> {
        let count = self.x.streams.ok_or("no residual streams")?.count;
        Ok(HyperConnection::from_weights(
            self.src.vector(&format!("{prefix}_norm.weight"))?,
            self.linear(&format!("{prefix}_down.weight"))?,
            self.linear(&format!("{prefix}_up.weight"))?,
            inject.then(|| self.linear(&format!("{prefix}_inject.weight"))).transpose()?,
            self.x.hidden,
            count,
            self.x.eps,
        ))
    }

    /// The projections named `{of}_q`, `{of}_k`, ...
    fn projections(&mut self, of: &str, a: &Attention) -> Result<GqaAttention, String> {
        let q_proj = self.biased(&format!("{of}_q"), a.bias)?;
        // No file has weights for it: it is made where the others are.
        let normed = a.normed_values && a.lender.is_none();
        let v_norm = normed.then(|| crate::nn::rms_norm(a.shape.head_dim, self.x.eps, &q_proj.weight.val().device()));
        Ok(GqaAttention {
            q_proj,
            k_proj: a.lender.is_none().then(|| self.biased(&format!("{of}_k"), a.k_bias)).transpose()?,
            v_proj: a.lender.is_none().then(|| self.biased(&format!("{of}_v"), a.bias)).transpose()?,
            o_proj: self.biased(&format!("{of}_output"), a.out_bias)?,
            q_norm: a.qk_norm.map(|_: QkNorm| self.norm(&format!("{of}_q_norm.weight"))).transpose()?,
            k_norm: a.qk_norm.filter(|_| a.lender.is_none()).map(|_| self.norm(&format!("{of}_k_norm.weight"))).transpose()?,
            v_norm,
            score_cap: self.x.caps.scores,
        })
    }

    fn attention(&mut self, l: usize, a: &Attention) -> Result<Mix, String> {
        let b = |f: &str| format!("blk.{l}.{f}");
        let attn = self.projections(&b("attn"), a)?;
        let Some(i) = a.indexer.filter(|i| i.ratio > 0) else { return Ok(Mix::Attention(attn, None)) };
        let host = |t: Tensor<1>| t.into_data().convert::<f32>().try_into_vec::<f32>().map_err(|e| format!("{e:?}"));
        #[allow(clippy::cast_possible_truncation)]
        let indexer = QsaIndexer {
            q_proj: self.linear(&b("indexer.q_proj.weight"))?,
            k_proj: self.linear(&b("indexer.k_proj.weight"))?,
            q_norm: host(self.src.vector(&b("indexer.q_norm.weight"))?)?,
            k_norm: host(self.src.vector(&b("indexer.k_norm.weight"))?)?,
            heads: i.heads,
            dim: i.dim,
            ratio: i.ratio,
            top_k: i.top_k,
            rope_dim: self.x.rope.dim,
            theta: self.x.rope.theta,
            eps: self.x.eps as f32,
        };
        Ok(Mix::Attention(attn, Some(Arc::new(indexer))))
    }

    fn delta(&mut self, l: usize) -> Result<Mix, String> {
        let b = |f: &str| format!("blk.{l}.{f}");
        let cfg = self.x.delta.ok_or("no DeltaNet shape")?;
        // The conv's padding and groups follow the shape; its weights are
        // made only when asked for.
        let mut net = GatedDeltaNet::init(&cfg, &self.host);
        net.qkv_proj = self.linear(&b("attn_qkv.weight"))?;
        net.z_proj = self.linear(&b("attn_gate.weight"))?;
        net.beta_proj = self.linear(&b("ssm_beta.weight"))?;
        net.alpha_proj = self.linear(&b("ssm_alpha.weight"))?;
        net.out_proj = self.linear(&b("ssm_out.weight"))?;
        net.dt_bias = Param::from_tensor(self.src.vector(&b("ssm_dt.bias"))?);
        net.a = Param::from_tensor(self.src.vector(&b("ssm_a"))?);
        net.norm = self.norm(&b("ssm_norm.weight"))?;
        net.conv1d.weight = Param::from_tensor(self.src.vector(&b("ssm_conv1d.weight"))?.reshape([cfg.conv_dim(), 1, cfg.conv_kernel]));
        Ok(Mix::DeltaNet(net))
    }

    /// The router of layer `l`, once it is known to choose.
    /// `own_bias`: the router has a bias of its own on its scores
    /// (`ffn_gate_inp.bias`).
    fn router(&mut self, l: usize, biased: bool, own_bias: bool, experts: usize, top_k: usize) -> Result<Linear, String> {
        let name = format!("blk.{l}.ffn_gate_inp.weight");
        let host = |t: Tensor<1>| t.into_data().convert::<f32>().try_into_vec::<f32>().map_err(|e| format!("{e:?}"));
        let bias = biased.then(|| self.src.vector(&format!("blk.{l}.exp_probs_b.bias")).and_then(host)).transpose()?;
        super::mixture::check_router(&self.src.whose(), l, &self.src.router(&name)?, bias.as_deref(), experts, top_k)?;
        self.biased(&format!("blk.{l}.ffn_gate_inp"), own_bias)
    }

    /// The stacked projections that make (or fold) the streams past the
    /// first: one `hidden → hidden` a stream, stored stream after stream.
    fn ends(&mut self, name: &str) -> Result<AltUpEnds, String> {
        let a = self.x.altup.ok_or("no alternating updates")?;
        let e = self.x.hidden;
        let flat = self.src.vector(name)?;
        if flat.dims()[0] != (a.inputs - 1) * e * e {
            return Err(format!("'{name}' holds {} values, {} streams of {e} want {}", flat.dims()[0], a.inputs, (a.inputs - 1) * e * e));
        }
        let proj = (0..a.inputs - 1)
            .map(|i| {
                // Stored [out, in] a stream, as every matrix here is.
                let w = flat.clone().narrow(0, i * e * e, e * e).reshape([e, e]).transpose();
                Linear { weight: Param::from_tensor(w), bias: None }
            })
            .collect();
        Ok(AltUpEnds { proj })
    }

    fn parts(&mut self, l: usize, layer: &Layer) -> Result<Parts, String> {
        let b = |f: &str| format!("blk.{l}.{f}");
        let e = self.x.hidden;
        // A layer whose experts lie end to end has what every token runs
        // stored the same way, and runs it by the same kernels.
        let packed = self.x.expert_widths.get(l).is_some_and(|w| !w.is_empty());
        let around = if self.x.streams.is_some() {
            Around::Streams([self.streams(&b("hc_attn"), true)?, self.streams(&b("hc_ffn"), true)?])
        } else {
            let norms = if layer.beside {
                let one = self.residual_norm(&b(layer.attn_norm))?;
                [one.clone(), one]
            } else {
                [self.residual_norm(&b(layer.attn_norm))?, self.residual_norm(&b(layer.ffn_norm))?]
            };
            let [mixed, fed] = SECOND_NORMS;
            if layer.after {
                Around::Norms(None, Some(norms))
            } else {
                Around::Norms(Some(norms), if layer.twice { Some([self.residual_norm(&b(mixed))?, self.residual_norm(&b(fed))?]) } else { None })
            }
        };
        let mix = match &layer.mixer {
            Mixer::Attention(a) => self.attention(l, a)?,
            Mixer::DeltaNet => self.delta(l)?,
            &Mixer::ShortConv { kernel } => {
                let mut conv = ShortConvConfig { hidden_size: e, kernel_len: kernel }.init(&self.host);
                conv.in_proj = self.linear(&b("shortconv.in_proj.weight"))?;
                conv.out_proj = self.linear(&b("shortconv.out_proj.weight"))?;
                conv.conv.weight = Param::from_tensor(self.src.vector(&b("shortconv.conv.weight"))?.reshape([e, 1, kernel]));
                Mix::ShortConv(conv, kernel)
            }
        };
        let cross = layer.cross.map(|a| Ok::<_, String>((self.residual_norm(&b(CROSS_NORM))?, self.projections(&b("cross_attn"), &a)?))).transpose()?;
        let ffn = match layer.ffn {
            FeedForward::Tower { act, bias, .. } if self.x.given => Ffn::Tower { up: self.biased(&b("ffn_up"), bias)?, down: self.biased(&b("ffn_down"), bias)?, act },
            FeedForward::Tower { .. } | FeedForward::Unrouted { .. } => return Err(format!("blk.{l} has no router")),
            FeedForward::Routed { shared, by, experts, top_k, act, ungated, beside, .. } => Ffn::Routed {
                router: match by {
                    Chosen::Router(route) => Some(Router {
                        linear: self.router(l, route.biased, ungated.is_some_and(|u| u.router_bias), experts, top_k)?,
                        gate: Gate {
                            score: route.score,
                            renormalize: route.renormalize,
                            bias: route.biased.then(|| self.src.vector(&b("exp_probs_b.bias")).map(Param::from_tensor)).transpose()?,
                            weighted: route.weighted,
                            off: Vec::new(),
                        },
                        scale: route.scaled.then(|| self.host(&b("ffn_gate_inp.scale"))).transpose()?,
                        per_expert: route.scaled.then(|| self.host(&b("ffn_down_exps.scale"))).transpose()?,
                        eps: self.x.eps,
                    }),
                    Chosen::Block { .. } => None,
                },
                shared: shared
                    .iter()
                    .filter(|x| ungated.is_none() && !((packed || x.count > 1) && !x.gated))
                    .map(|x| {
                        let gate = x.gated.then(|| self.src.vector(&b("ffn_gate_inp_shexp.weight")).map(Param::from_tensor)).transpose()?;
                        Ok::<_, String>(self.shared(l, *x, act)?.into_iter().map(|m| (m, gate.clone())).collect::<Vec<_>>())
                    })
                    .collect::<Result<Vec<_>, _>>()?
                    .into_iter()
                    .flatten()
                    .collect(),
                bias: ungated.filter(|u| u.down_bias).map(|_| self.src.vector(&b("ffn_down.bias"))).transpose()?,
                beside: beside
                    .map(|_| -> Result<Beside, String> {
                        if self.x.streams.is_some() || self.x.post || layer.after {
                            return Err(format!("blk.{l}'s dense part beside its experts over residual streams, post norms or norms on the parts' outputs is not implemented"));
                        }
                        Ok(Beside {
                            mlp: self.dense(l, act)?,
                            pre2: self.residual_norm(&b("pre_ffw_norm_2.weight"))?,
                            post1: self.residual_norm(&b("post_ffw_norm_1.weight"))?,
                            post2: self.residual_norm(&b("post_ffw_norm_2.weight"))?,
                        })
                    })
                    .transpose()?,
                plain: match (ungated, shared) {
                    (Some(u), Some(x)) => self.plain_shared(l, x, End { act, gated: false, bias: u.shared_bias })?,
                    (None, Some(x)) if (packed || x.count > 1) && !x.gated => self.plain_shared(l, x, End { act, gated: true, bias: false })?,
                    _ => Vec::new(),
                },
            },
        };
        let ngram = layer
            .ngram
            .map(|n| -> Result<PleBlock, String> {
                let weights = PleWeights {
                    key: self.linear(&b("ple_key.weight"))?,
                    value: self.linear(&b("ple_value.weight"))?,
                    norm_key: self.src.vector(&b("ple_norm_key.weight"))?,
                    norm_query: self.src.vector(&b("ple_norm_query.weight"))?,
                    norm_conv: self.src.vector(&b("ple_norm_conv.weight"))?,
                    conv: self.src.vector(&b("ple_conv1d.weight"))?,
                };
                Ok(PleBlock::from_weights(weights, e, self.x.streams.map_or(1, |s| s.count), n.kernel, n.dilation, self.x.eps))
            })
            .transpose()?;
        let rows = self
            .x
            .layer_rows
            .map(|r| -> Result<LayerInput, String> {
                Ok(LayerInput { down: self.linear(&b("inp_gate.weight"))?, up: self.linear(&b("proj.weight"))?, norm: self.norm(&b("post_norm.weight"))?, act: r.act, start: l * r.width })
            })
            .transpose()?;
        let altup = self
            .x
            .altup
            .map(|a| -> Result<(AltUp, Laurel), String> {
                Ok((
                    AltUp {
                        router: self.linear(&b("altup_router.weight"))?,
                        router_norm: self.norm(&b("altup_router_norm.weight"))?,
                        predict_coef: self.linear(&b("altup_predict_coef.weight"))?,
                        correct_coef: self.linear(&b("altup_correct_coef.weight"))?,
                        correct_scale: Param::from_tensor(self.src.vector(&b("altup_correct_scale.weight"))?),
                        inputs: a.inputs,
                        active: a.active,
                    },
                    Laurel {
                        left: self.linear(&b("laurel_l.weight"))?,
                        right: self.linear(&b("laurel_r.weight"))?,
                        post_norm: self.norm(&b("laurel_post_norm.weight"))?,
                    },
                ))
            })
            .transpose()?;
        let scale = layer
            .scaled
            .then(|| self.src.vector(&b("layer_output_scale.weight"))?.into_data().convert::<f32>().try_into_vec::<f32>().map(|v| v[0]).map_err(|e| format!("{e:?}")))
            .transpose()?;
        Ok(Parts { around, mix, cross, ffn, ngram, rows, altup, scale })
    }
}

/// The residual, a mixer's packed output, a block's input and its output. On
/// a plain residual a part runs in one slot.
#[derive(Clone, Copy)]
struct Slots {
    res: Slot,
    mix: Slot,
    inp: Slot,
    out: Slot,
}

/// Where every layer's own rows wait for it (a plain residual uses the first
/// two slots).
const SIDE: Slot = 2;

/// Where the choice of experts of a block of layers waits for them, behind
/// every slot of either residual.
const ROUTE: Slot = 4;

/// Where a dense part beside routed experts waits for them (plain residual
/// only; streams use it as their output slot and never have one).
const BESIDE: Slot = 3;

/// A graph being written.
struct Write<'a> {
    x: &'a Features,
    rope: Rope,
    /// Of the layers with a window.
    local: Rope,
    /// The KV state of each trunk layer with attention.
    states: Vec<usize>,
    g: Graph,
    s: Slots,
    /// Name nodes for the diagnostics (the trunk's only: the draft layer's
    /// would be taken for a trunk layer's).
    named: bool,
}

impl<'a> Write<'a> {
    fn new(x: &'a Features, rope: &Rope, modality: Modality) -> Self {
        // Alternating updates: the predictions wait in `mix`, the active
        // stream in 3 and the low-rank path in 6, beside the rows in SIDE
        // and the experts' choice in ROUTE; a part runs in 5.
        let s = if x.altup.is_some() {
            Slots { res: 0, mix: 1, inp: 5, out: 5 }
        } else if x.streams.is_some() {
            Slots { res: 0, mix: 1, inp: 2, out: 3 }
        } else {
            Slots { res: 0, mix: 1, inp: 1, out: 1 }
        };
        Self { x, rope: rope.clone(), local: if x.local.is_some() { x.local() } else { rope.clone() }, states: Vec::new(), g: Graph::new(modality, x.hidden, x.vocab, x.eos.clone()), s, named: true }
    }

    fn push(&mut self, block: Block, inputs: &[Slot], output: Slot, tag: impl FnOnce() -> Tag) {
        let n = self.g.push(block, inputs, output, Origin::Exact);
        if self.named {
            let tag = tag();
            if !tag.name.is_empty() {
                self.g.tag(n, tag);
            }
        }
    }

    fn quiet(&mut self, block: Block, inputs: &[Slot], output: Slot) {
        self.push(block, inputs, output, || Tag::new(""));
    }

    /// From the residual to a part's input.
    fn enter(&mut self, around: &Around, side: usize, li: usize) {
        let s = self.s;
        match around {
            // Normed on the way out; the part's output slot is not the
            // residual, so it reads that.
            Around::Norms(None, _) => {}
            Around::Norms(Some(..), _) if self.x.post => {}
            Around::Norms(Some(n), _) => self.quiet(n[side].clone().block(), &[s.res], s.inp),
            Around::Streams(hc) => {
                self.quiet(Block::HcMix(hc[side].clone()), &[s.res], s.mix);
                let e = self.x.hidden;
                self.push(Block::Narrow { start: 0, len: e }, &[s.mix], s.inp, || Tag::new(format!("hc_mixed-{li}")).occ(side));
            }
        }
    }

    /// The slot a part reads.
    fn read(&self, around: &Around) -> Slot {
        if self.x.post || matches!(around, Around::Norms(None, _)) { self.s.res } else { self.s.inp }
    }

    /// A part's output back into the residual.
    fn leave(&mut self, around: &Around, side: usize, li: usize) {
        let s = self.s;
        if let Around::Norms(_, Some(n)) = around {
            self.quiet(n[side].clone().block(), &[s.out], s.out);
        }
        match self.x.streams.map(|s| s.count) {
            None => self.push(Block::Add, &[s.res, s.out], s.res, || Tag::new(if side == 1 { format!("l_out-{li}") } else { String::new() })),
            Some(streams) => self.push(Block::HcCombine { streams }, &[s.res, s.out, s.mix], s.res, || {
                Tag::new(format!("{}-{li}", if side == 1 { "l_last" } else { "hc_combine" })).groups(streams)
            }),
        }
        if let (Around::Norms(Some(n), _), true) = (around, self.x.post) {
            self.quiet(n[side].clone().block(), &[s.res], s.res);
        }
    }

    /// A layer's token mixer as a block, and llama.cpp's name for its
    /// output.
    fn mixer_block(&mut self, li: usize, layer: &Layer, mix: Mix) -> (Block, &'static str) {
        let s = self.s;
        let had = self.x.folded.as_ref().and_then(|f| Some(Folds { rot: f.rot.clone(), folds: *f.layers.get(li)? }));
        match (mix, layer.mixer) {
            (Mix::Attention(attn, indexer), Mixer::Attention(a)) => {
                let state = match a.lender {
                    Some(l) => self.states[l],
                    None if self.x.causal => self.g.new_state(StateKind::Kv),
                    None => usize::MAX,
                };
                self.states.resize(li + 1, usize::MAX);
                self.states[li] = state;
                if let Some(indexer) = indexer {
                    let state = self.g.new_state(StateKind::Index);
                    self.quiet(Block::Indexer { indexer, state }, &[s.inp], s.inp);
                }
                let rope = (self.x.positions.is_none() && !self.x.given && a.rope).then(|| if a.local { self.local.clone() } else { self.rope.clone() });
                (Block::Attn { attn, kind: match (self.x.causal, self.x.given) {
                    (true, _) if a.lender.is_some() => AttnKind::Borrowed,
                    (true, _) => AttnKind::Causal,
                    (false, true) => AttnKind::Turned { cos: 0, sin: 1 },
                    (false, false) => AttnKind::Bidirectional,
                }, shape: a.shape, rope, output_gate: a.output_gate, state, had, window: a.window }, "attn_output")
            }
            (Mix::ShortConv(conv, kernel), _) => (Block::ShortConv { conv, kernel, state: self.g.new_state(StateKind::Conv) }, "block_out"),
            (Mix::DeltaNet(net), _) => {
                let cfg = self.x.delta.expect("a DeltaNet layer has a shape");
                (Block::Delta { net, cfg, state: self.g.new_state(StateKind::Delta), had }, "linear_attn_out")
            }
            (Mix::Attention(..), _) => unreachable!("parts follow the layer's features"),
        }
    }

    /// Layer `li` over the residual.
    fn layer(&mut self, li: usize, layer: &Layer, p: Parts, fed: Fed, ngram: Option<&Arc<PleInput>>) {
        if p.altup.is_some() {
            return self.layer_altup(li, layer, p, fed.blocks());
        }
        let s = self.s;
        if let (Some(block), Some(input)) = (p.ngram, ngram) {
            let state = self.g.new_state(StateKind::Ple);
            let streams = self.x.streams.map_or(1, |s| s.count);
            let node = PleNode { block, input: Arc::clone(input), state, advance: true };
            self.push(Block::Ple(node), &[s.res], s.res, || Tag { ple_out: Some(li), ..Tag::new(format!("ple_out-{li}")).groups(streams) });
        }
        self.enter(&p.around, 0, li);
        let (block, name) = self.mixer_block(li, layer, p.mix);
        // llama.cpp's names, which differ between the two residuals.
        let name = if self.x.streams.is_some() { name } else { "block_out" };
        // Beside the feed-forward part, attention's output waits in its
        // own slot while the part reads the same normed residual; both
        // join the residual after it.
        let beside = layer.beside;
        self.push(block, &[self.read(&p.around)], if beside { SIDE } else { s.out }, || Tag::new(format!("{name}-{li}")));
        if !beside {
            self.leave(&p.around, 0, li);
        }
        if let (Some((norm, attn)), Some(a)) = (p.cross, layer.cross) {
            let memory = self.g.new_state(StateKind::Memory);
            self.quiet(norm.block(), &[s.res], s.inp);
            self.quiet(Block::Attn { attn, kind: AttnKind::Cross { memory }, shape: a.shape, rope: None, output_gate: false, state: 0, had: None, window: None }, &[s.inp], s.out);
            self.quiet(Block::Add, &[s.res, s.out], s.res);
        }
        if !beside || matches!(&fed, Fed::Experts { beside: Some(_), .. }) {
            self.enter(&p.around, 1, li);
        }
        if let Fed::Experts { layer: experts, route, beside: Some(beside) } = &fed {
            // Gemma 4's mixture: the router chooses off the residual, the
            // dense part runs on the feed-forward norm, the experts on
            // their own norm off the residual; each is normed, they are
            // added, and `leave` norms the sum before it joins.
            let route = route.clone().expect("a beside layer routes first");
            self.quiet(Block::Route(route), &[s.res], ROUTE);
            self.quiet(Block::Mlp(beside.mlp.clone()), &[s.inp], BESIDE);
            self.quiet(beside.post1.clone().block(), &[BESIDE], BESIDE);
            self.quiet(beside.pre2.clone().block(), &[s.res], s.out);
            self.quiet(Block::Experts(experts.clone()), &[s.out, ROUTE], s.out);
            self.quiet(beside.post2.clone().block(), &[s.out], s.out);
            self.push(Block::Add, &[BESIDE, s.out], s.out, || Tag::new(format!("ffn_out-{li}")));
            self.leave(&p.around, 1, li);
            if let Some(rows) = p.rows {
                self.quiet(Block::LayerInput(rows), &[s.res, SIDE], s.out);
                self.quiet(Block::Add, &[s.res, s.out], s.res);
            }
            if let Some(by) = p.scale {
                self.quiet(Block::Scale(by), &[s.res], s.res);
            }
            return;
        }
        self.feed(li, fed.blocks(), self.read(&p.around));
        if beside {
            self.quiet(Block::Add, &[s.res, SIDE], s.res);
        }
        self.leave(&p.around, 1, li);
        if let Some(rows) = p.rows {
            self.quiet(Block::LayerInput(rows), &[s.res, SIDE], s.out);
            self.quiet(Block::Add, &[s.res, s.out], s.res);
        }
        if let Some(by) = p.scale {
            self.quiet(Block::Scale(by), &[s.res], s.res);
        }
    }

    /// A layer's feed-forward blocks, reading `from` and writing the
    /// output slot.
    fn feed(&mut self, li: usize, ffn: Vec<Block>, from: Slot) {
        let s = self.s;
        let (mut from, last) = (from, ffn.len() - 1);
        for (i, block) in ffn.into_iter().enumerate() {
            let follows = match &block {
                // It stays there for the rest of the block, whose layers all
                // read what goes into them beside it.
                Block::Route(_) => {
                    self.quiet(block, &[from], ROUTE);
                    continue;
                }
                Block::Experts(e) => matches!(e.routed.by, By::Block { .. }),
                _ => false,
            };
            let inputs = [from, ROUTE];
            self.push(block, &inputs[..1 + usize::from(follows)], s.out, || Tag::new(if i == last { format!("ffn_out-{li}") } else { String::new() }));
            from = s.out;
        }
    }

    /// Layer `li` over parallel residual streams: predict, run on the
    /// active stream beside the low-rank path, correct, and add the
    /// layer's own rows beside the active stream.
    fn layer_altup(&mut self, li: usize, layer: &Layer, p: Parts, ffn: Vec<Block>) {
        let s = self.s;
        let e = self.x.hidden;
        let (altup, laurel) = p.altup.clone().expect("an alternating layer");
        let Around::Norms(Some(before), after) = &p.around else { unreachable!("alternating updates stand on norms") };
        let (before, after) = (before.clone(), after.clone());
        // The predictions wait in `mix`, the active stream in 3, the
        // low-rank path in 6; a part runs in the output slot.
        self.push(Block::AltUpPredict(altup.clone()), &[s.res], s.mix, || Tag::new(format!("altup_pred-{li}")).groups(altup.inputs));
        self.quiet(Block::Narrow { start: altup.active * e, len: e }, &[s.mix], 3);
        self.quiet(before[0].clone().block(), &[3], s.inp);
        self.quiet(Block::Laurel(laurel), &[s.inp], 6);
        let (block, _) = self.mixer_block(li, layer, p.mix);
        self.push(block, &[s.inp], s.out, || Tag::new(format!("block_out-{li}")));
        if let Some(after) = &after {
            self.quiet(after[0].clone().block(), &[s.out], s.out);
        }
        self.quiet(Block::Add, &[3, s.out], s.out);
        self.quiet(Block::Add, &[s.out, 6], s.out);
        // Attention and the low-rank path join the active stream at the
        // root of a half; what the feed-forward part adds joins whole.
        self.quiet(Block::Scale(std::f32::consts::FRAC_1_SQRT_2), &[s.out], 3);
        self.quiet(before[1].clone().block(), &[3], s.inp);
        self.feed(li, ffn, s.inp);
        if let Some(after) = &after {
            self.quiet(after[1].clone().block(), &[s.out], s.out);
        }
        self.quiet(Block::Add, &[3, s.out], s.out);
        self.push(Block::AltUpCorrect(altup.clone()), &[s.mix, s.out], s.res, || Tag::new(format!("l_out-{li}")).groups(altup.inputs));
        if let Some(rows) = p.rows {
            let rows = AltUpRows { rows, scale: altup.correct_scale.clone(), inputs: altup.inputs, active: altup.active };
            self.quiet(Block::AltUpRows(rows), &[s.res, SIDE], s.res);
        }
        if let Some(by) = p.scale {
            self.quiet(Block::Scale(by), &[s.res], s.res);
        }
    }

    /// From the residual to the logits. `tap`: a draft head reads the hidden
    /// state here.
    fn tail(mut self, last: Last, head: Option<Head>, tap: bool) -> Result<Graph, String> {
        let s = self.s;
        let end = match last {
            Last::Norm(n) => {
                if let Some(n) = n {
                    self.quiet(n.block(), &[s.res], s.res);
                }
                if tap {
                    self.quiet(Block::Tap, &[s.res], s.res);
                }
                s.res
            }
            Last::Streams(hc) => {
                // The draft head reads every stream, before the last mixer.
                if tap {
                    self.quiet(Block::Tap, &[s.res], s.res);
                }
                // What follows is work per token: only the rows asked for.
                if head.is_some() {
                    self.quiet(Block::LogitSpan, &[s.res], s.res);
                }
                self.push(Block::HcMix(hc), &[s.res], s.inp, || Tag::new("result_norm"));
                s.inp
            }
        };
        if let Some(f) = self.x.folded.as_ref().filter(|f| f.head && head.is_some()) {
            self.quiet(Block::Rotate { rot: f.rot.clone(), inverse: false }, &[end], end);
        }
        if let Some(head) = head {
            self.quiet(Block::Head(head), &[end], end);
        }
        self.g.finalize()?;
        Ok(self.g)
    }
}

/// What follows the last layer.
enum Last {
    /// `None`: each part was normed already.
    Norm(Option<Norm>),
    Streams(HyperConnection),
}

/// What the first layer's rows come from.
enum Input {
    Tokens(Embedding),
    /// A stem of convolutions over feature frames, a `GELU` after each.
    Frames(Vec<Conv>),
    /// As the caller gives them.
    Rows,
}

fn input(x: &Features, r: &mut Reader<'_>) -> Result<Input, String> {
    if x.given {
        return Ok(Input::Rows);
    }
    if x.stem.is_empty() {
        return Ok(Input::Tokens(Embedding { weight: r.src.table("token_embd.weight")? }));
    }
    let conv = |(i, c): (usize, &super::features::StemConv)| -> Result<Conv, String> {
        let w = r.src.vector(&format!("conv1d.{i}.weight"))?.reshape([c.out, c.inp, c.kernel]);
        let side = c.kernel / 2;
        let spec = ConvSpec::new(c.kernel).with_stride(c.stride).with_pad(Pad::Explicit(side, side));
        Ok(Conv::new(w, Some(r.src.vector(&format!("conv1d.{i}.bias"))?), spec))
    };
    x.stem.iter().enumerate().map(conv).collect::<Result<_, _>>().map(Input::Frames)
}

/// What stands beside the token rows going in, loaded: learned positions
/// and segment kinds where the model has them, and the norm over the sum.
struct Positions {
    table: Option<Block>,
    norm: Option<Norm>,
}

fn positions(x: &Features, r: &mut Reader<'_>) -> Result<Positions, String> {
    let pos = x.positions.map(|_| r.rows("position_embd.weight", x.table)).transpose()?;
    let types = x.types.map(|_| r.rows("token_types.weight", x.table)).transpose()?;
    let table = match (pos, types) {
        (Some(pos), None) => Some(Block::PosSlice(pos)),
        (None, None) => None,
        (pos, types) => Some(Block::PosEmbed { pos, types }),
    };
    Ok(Positions { table, norm: x.emb_normed.then(|| r.residual_norm("token_embd_norm.weight")).transpose()? })
}

/// Whether the final norm takes the logits' divisor: a head is linear in it,
/// and an encoder has no logits.
fn head_divides(x: &Features) -> bool {
    x.output != Output::Hidden && x.scales.logits.to_bits() != 1f32.to_bits()
}

/// The model `x` describes over the weights of `src`: its graph, the draft
/// graph on [`Graph::mtp`].
///
/// # Errors
/// A weight `src` does not give, or features that make no runnable graph.
pub(crate) fn build(x: &Features, src: &mut dyn Weights) -> Result<Graph, String> {
    let mut r = Reader { x, src, host: crate::backend::cpu_device() };
    let input = input(x, &mut r)?;
    let widen = (x.table != x.hidden).then(|| r.biased("token_embd_proj", true)).transpose()?;
    let positions = positions(x, &mut r)?;
    let mut parts = x.blocks().map(|(l, layer)| r.parts(l, layer)).collect::<Result<Vec<_>, _>>()?;
    let last = match x.streams {
        Some(_) => Last::Streams(r.streams("output_hc", false)?),
        None => {
            let mut n = x.out_norm.map(|n| r.residual_norm(n)).transpose()?;
            let by = |p: &mut Param<Tensor<1>>| *p = Param::from_tensor(p.val().div_scalar(x.scales.logits));
            match &mut n {
                Some(Norm::Rms(n)) if head_divides(x) => by(&mut n.gamma),
                Some(Norm::Layer(n)) if head_divides(x) => {
                    by(&mut n.gamma);
                    n.beta.iter_mut().for_each(by);
                }
                _ => {}
            }
            Last::Norm(n)
        }
    };
    let mut rope = x.rope();
    if x.rope.stored {
        let v = r.src.vector("rope_freqs.weight")?.into_data().convert::<f32>().try_into_vec::<f32>().map_err(|e| format!("{e:?}"))?;
        if !v.iter().all(|v| v.is_finite() && *v > 0.0) {
            return Err("'rope_freqs.weight' holds a factor that is not positive".into());
        }
        rope.divide = Some(v.into());
    }
    let layer_rows = x
        .layer_rows
        .map(|n| -> Result<LayerRows, String> {
            // Rows of a table are scaled by the root of their width, like the
            // tokens', and the sum of the two by the root of a half. The
            // projection is of unit rows and scaled by the root of theirs,
            // which only its norm's epsilon sees.
            #[allow(clippy::cast_precision_loss)]
            let (d, e) = (n.width as f32, x.hidden as f64);
            let mut norm = r.norm_at("per_layer_proj_norm.weight", x.eps * e)?;
            norm.gamma = Param::from_tensor(norm.gamma.val().mul_scalar(std::f32::consts::FRAC_1_SQRT_2));
            Ok(LayerRows {
                table: Embedding { weight: r.src.table(crate::nn::ple::PLE_TABLE_TENSOR)? },
                proj: r.linear("per_layer_model_proj.weight")?,
                norm,
                scale: (d / 2.0).sqrt(),
            })
        })
        .transpose()?;
    let ends = x
        .altup
        .map(|_| -> Result<(AltUpEnds, AltUpEnds), String> { Ok((r.ends("altup_proj.weight")?, r.ends("altup_unembd_proj.weight")?)) })
        .transpose()?;
    let head = match x.output {
        Output::Head => Some(Head::Linear(r.linear("output.weight")?)),
        Output::Tied => Some(Head::Tied),
        Output::Hidden => None,
    };
    let trunk = x.layers.len();
    let ngram = x.layers.iter().find_map(|l| l.ngram).map(|n| r.src.ngram(n.width).map(Arc::new)).transpose()?;
    // The draft layer's own two ends.
    let draft = (parts.len() > trunk)
        .then(|| -> Result<_, String> {
            let b = |f: &str| format!("blk.{trunk}.nextn.{f}");
            let start = MtpInput {
                eh_proj: r.linear(&b("eh_proj.weight"))?,
                enorm: r.norm(&b("enorm.weight"))?,
                hnorm: r.norm(&b("hnorm.weight"))?,
                streams: x.streams.map_or(1, |s| s.count),
                hidden: x.hidden,
            };
            let last = match x.streams {
                Some(_) => Last::Streams(r.streams(&b("hc_head"), false)?),
                None => Last::Norm(Some(Norm::Rms(r.norm(&b("shared_head_norm.weight"))?))),
            };
            Ok((start, last))
        })
        .transpose()?;
    let mut ffns = feed_forwards(x, &mut parts, r.src)?.into_iter();
    let mut parts = parts.into_iter();

    let modality = match (&head, &input) {
        (Some(_), _) => Modality::CausalLm,
        (None, Input::Tokens(_)) => Modality::Encoder,
        (None, Input::Frames(_) | Input::Rows) => Modality::FeatureEncoder,
    };
    let mut w = Write::new(x, &rope, modality);
    let s = w.s;
    let first = if x.streams.is_some() || x.altup.is_some() { s.inp } else { s.res };
    match &input {
        Input::Tokens(table) if x.streams.is_none() && x.altup.is_none() => w.quiet(Block::Embed(table.clone()), &[], first),
        Input::Tokens(table) => w.push(Block::Embed(table.clone()), &[], first, || Tag::new("model.input_embed")),
        Input::Rows => w.quiet(Block::Features, &[], first),
        Input::Frames(convs) => {
            w.quiet(Block::Features, &[], first);
            for c in convs {
                w.quiet(Block::conv(c.shallow()), &[first], first);
                w.quiet(Block::Act(Activation::Gelu), &[first], first);
            }
            w.quiet(Block::Transpose, &[first], first);
        }
    }
    if let Some(f) = x.folded.as_ref().filter(|f| f.table) {
        w.quiet(Block::Rotate { rot: f.rot.clone(), inverse: true }, &[first], first);
    }
    let table = x.scales.table / x.scales.part;
    if table.to_bits() != 1f32.to_bits() {
        w.quiet(Block::Scale(table), &[first], first);
    }
    if let Some(rows) = layer_rows {
        w.quiet(Block::LayerRows(rows), &[first], SIDE);
    }
    if let Some(table) = positions.table {
        w.quiet(table, &[first], first);
    }
    if let Some(n) = positions.norm {
        w.quiet(n.block(), &[first], first);
    }
    if let Some(l) = widen {
        w.quiet(Block::Linear(super::layers::linear(l, super::layers::EXPERTS)), &[first], first);
    }
    if let Some(streams) = x.streams {
        w.quiet(Block::HcExpand { streams: streams.count }, &[s.inp], s.res);
    }
    if let Some((expand, _)) = &ends {
        w.quiet(Block::AltUpExpand(expand.clone()), &[s.inp], s.res);
    }
    for (li, layer) in x.layers.iter().enumerate() {
        let (p, f) = (parts.next().expect("one a block"), ffns.next().expect("one a block"));
        for pass in 1..x.passes {
            w.layer((pass - 1) + li * x.passes, layer, p.clone(), f.clone(), None);
        }
        w.layer(li * x.passes + x.passes - 1, layer, p, f, ngram.as_ref());
    }
    if let Some((_, collapse)) = &ends {
        w.quiet(Block::AltUpCollapse(collapse.clone()), &[s.res], s.res);
    }
    // The draft head: the trunk's, or its table as a matrix (a draft graph
    // has no token table to tie to).
    let shared = match &head {
        Some(Head::Linear(l)) => Some(l.clone()),
        Some(Head::Tied) if draft.is_some() => match &input {
            Input::Tokens(table) => Some(crate::nn::linear_from(crate::nn::kquant::embed_table(&table.weight).transpose(), None)),
            Input::Frames(_) | Input::Rows => return Err("a tied head without a token table".into()),
        },
        _ => None,
    };
    w.g.max_positions = x.max_positions;
    w.g.logit_cap = x.caps.logits;
    let mut g = w.tail(last, head, draft.is_some())?;
    if let (Some((start, last)), Some(layer)) = (draft, &x.draft) {
        let mut w = Write::new(x, &rope, Modality::CausalLm);
        w.named = false;
        w.g.logit_cap = x.caps.logits;
        w.quiet(Block::Features, &[], s.inp);
        w.quiet(Block::MtpInput(start), &[s.inp], s.res);
        let (p, f) = (parts.next().expect("the draft layer"), ffns.next().expect("the draft layer"));
        w.layer(trunk, layer, p, f, None);
        g.mtp = Some(Arc::new(w.tail(last, shared.map(Head::Linear), true)?));
    }
    Ok(g)
}

/// The nodes of a layer's feed-forward part.
#[derive(Clone)]
enum Fed {
    /// `route`: the choice this layer makes first, for its block.
    Experts { layer: ExpertLayer, route: Option<RouteLayer>, beside: Option<Beside> },
    Tower { up: Linear, down: Linear, act: Activation },
}

impl Fed {
    fn blocks(&self) -> Vec<Block> {
        let linear = |l: &Linear| Block::Linear(super::layers::linear(l.clone(), super::layers::EXPERTS));
        match self {
            Self::Experts { layer, route, .. } => route.clone().map(Block::Route).into_iter().chain([Block::Experts(layer.clone())]).collect(),
            Self::Tower { up, down, act } => vec![linear(up), Block::Act(*act), linear(down)],
        }
    }
}

/// Every block's feed-forward part. The routed layers' experts are the rows
/// of one pool, the experts all its tokens share beside them.
fn feed_forwards(x: &Features, parts: &mut [Parts], src: &mut dyn Weights) -> Result<Vec<Fed>, String> {
    let routed: Vec<usize> = x.blocks().filter(|(_, l)| matches!(l.ffn, FeedForward::Routed { .. })).map(|(l, _)| l).collect();
    let experts: Vec<usize> = x.blocks().filter_map(|(_, l)| if let FeedForward::Routed { experts, .. } = l.ffn { Some(experts) } else { None }).collect();
    let pool = match experts.first() {
        None => None,
        Some(&n) if experts.iter().any(|&m| m != n) => return Err(format!("routed layers of {experts:?} experts: one count is implemented (not {n} beside others)")),
        Some(&n) => {
            let mut acts = x.blocks().filter_map(|(_, l)| if let FeedForward::Routed { act, .. } = l.ffn { Some(act) } else { None });
            let act = acts.next().ok_or("a routed layer")?;
            if acts.any(|a| a != act) {
                return Err("routed layers with different activations: one is implemented".into());
            }
            // Experts end to end are the units of their layer's matrices, cut
            // at their widths; the others come from banks.
            let widths = |l: usize| x.expert_widths.get(l).filter(|w| !w.is_empty());
            let stacked: Vec<usize> = routed.iter().copied().filter(|&l| widths(l).is_none()).collect();
            let mut banks = if stacked.is_empty() { Vec::new() } else { src.experts(&stacked, n, act)? }.into_iter();
            let mut rows = Vec::with_capacity(routed.len());
            for &l in &routed {
                let plain = x.blocks().nth(l).and_then(|(_, f)| if let FeedForward::Routed { ungated, .. } = f.ffn { ungated } else { None });
                if let Some(widths) = widths(l) {
                    rows.push(src.packed_experts(l, "exps", widths, End { act, gated: plain.is_none(), bias: plain.is_some_and(|u| u.up_bias) })?);
                } else if plain.is_some() {
                    return Err(format!("blk.{l}'s experts have no widths"));
                } else {
                    rows.push(banks.next().ok_or("a row a routed layer")?);
                }
            }
            let shared = routed.iter().map(|&l| if let Ffn::Routed { shared, .. } = &parts[l].ffn { shared.clone() } else { Vec::new() }).collect();
            let pool = super::moe::with_shared(rows, shared);
            for (row, &l) in routed.iter().enumerate() {
                if let Ffn::Routed { bias, plain, .. } = &parts[l].ffn {
                    pool.set_bias(row, bias.clone());
                    pool.set_plain_always(row, plain.clone());
                }
            }
            Some(Arc::new(pool))
        }
    };
    let row = |l: usize| routed.iter().position(|&r| r == l).ok_or_else(|| format!("blk.{l} routes nothing"));
    let ones = |l: usize| matches!(x.blocks().nth(l), Some((_, Layer { ffn: FeedForward::Routed { by: Chosen::Router(r), .. }, .. })) if !r.weighted);
    let leads = |l: usize| x.blocks().any(|(_, f)| matches!(f.ffn, FeedForward::Routed { by: Chosen::Block { leader }, .. } if leader == l));
    parts
        .iter()
        .zip(x.blocks())
        .map(|(p, (l, layer))| match (&p.ffn, layer.ffn) {
            (Ffn::Tower { up, down, act }, _) => Ok(Fed::Tower { up: up.clone(), down: down.clone(), act: *act }),
            (Ffn::Routed { router, beside, .. }, FeedForward::Routed { experts: n_experts, top_k, by, .. }) => {
                let pool = pool.as_ref().ok_or("routed layers have a pool")?;
                let (by, route) = match (by, router) {
                    (Chosen::Block { leader }, None) => (By::Block { leader: row(leader)?, ones: ones(leader) }, None),
                    // Its own layer runs the choice like the ones behind it.
                    // Beside a dense part the router reads the residual, not
                    // what the experts read, so its choice is made first.
                    (Chosen::Router(_), Some(r)) if leads(l) || beside.is_some() => {
                        let route = RouteLayer { pool: Arc::clone(pool), layer: row(l)?, router: r.clone(), n_experts, top_k };
                        (By::Block { leader: row(l)?, ones: ones(l) }, Some(route))
                    }
                    (Chosen::Router(_), Some(r)) => (By::Router(r.clone()), None),
                    _ => return Err("parts follow the layer's features".into()),
                };
                Ok(Fed::Experts { layer: ExpertLayer { pool: Arc::clone(pool), layer: row(l)?, routed: Routed { n_experts, top_k, by } }, route, beside: beside.clone() })
            }
            _ => Err("parts follow the layer's features".into()),
        })
        .collect()
}
