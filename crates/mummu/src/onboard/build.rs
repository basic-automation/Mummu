//! The one builder: a model's [`Features`] and a [`Weights`] of its weights
//! into a [`Graph`]. Trunk and draft layers, plain residuals and
//! hyper-connected streams, every mixer and every feed-forward part go
//! through the same few functions; a dense feed-forward part becomes a row
//! of experts like a routed one.

use std::sync::Arc;

use burn::module::Param;
use burn::nn::{Embedding, Linear, RmsNorm};
use burn::tensor::Tensor;

use super::features::{Attention, Features, FeedForward, Layer, Mixer, Output, QkNorm};
use super::ir::{AttnKind, Block, Folds, Gate, Graph, Head, Modality, MtpInput, Origin, PartFfn, PleNode, Rope, RoutedFfn, Slot, StateKind, Tag};
use super::weights::Weights;
use crate::nn::hyper::HyperConnection;
use crate::nn::ple::{PleBlock, PleInput, PleWeights};
use crate::nn::qsa::QsaIndexer;
use crate::nn::{ExpertPool, GatedDeltaNet, GqaAttention, ShortConv, ShortConvConfig, SwiGluMlp};

/// What stands around a layer's two parts: a norm each on the plain
/// residual, or a mixer each over residual streams.
enum Around {
    Norms([RmsNorm; 2]),
    Streams([HyperConnection; 2]),
}

/// A layer's token mixer, loaded.
enum Mix {
    Attention(GqaAttention, Option<Arc<QsaIndexer>>),
    ShortConv(ShortConv, usize),
    DeltaNet(GatedDeltaNet),
}

/// A layer's feed-forward part, loaded: the whole of a dense one, or a
/// router (and the bias on its choice) with the expert every token shares.
enum Ffn {
    Dense(SwiGluMlp),
    Routed { router: Linear, shared: Option<SwiGluMlp>, gate: Option<Param<Tensor<1>>>, bias: Option<Param<Tensor<1>>> },
}

struct Parts {
    around: Around,
    mix: Mix,
    ffn: Ffn,
    ngram: Option<PleBlock>,
}

/// Weights by name for the modules that hold them.
struct Reader<'a> {
    x: &'a Features,
    src: &'a mut dyn Weights,
    host: burn::tensor::Device,
}

impl Reader<'_> {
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
    fn residual_norm(&mut self, name: &str) -> Result<RmsNorm, String> {
        self.norm_at(name, self.x.eps / f64::from(self.x.scales.part).powi(2))
    }

    fn norm_at(&mut self, name: &str, eps: f64) -> Result<RmsNorm, String> {
        let gamma = self.src.vector(name)?;
        let mut n = crate::nn::rms_norm(gamma.dims()[0], eps, &self.host);
        n.gamma = Param::from_tensor(gamma);
        Ok(n)
    }

    fn mlp(&mut self, l: usize, suffix: &str) -> Result<SwiGluMlp, String> {
        Ok(SwiGluMlp {
            gate_proj: self.linear(&format!("blk.{l}.ffn_gate{suffix}.weight"))?,
            up_proj: self.linear(&format!("blk.{l}.ffn_up{suffix}.weight"))?,
            down_proj: self.linear(&format!("blk.{l}.ffn_down{suffix}.weight"))?,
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

    fn attention(&mut self, l: usize, a: &Attention) -> Result<Mix, String> {
        let b = |f: &str| format!("blk.{l}.{f}");
        let attn = GqaAttention {
            q_proj: self.biased(&b("attn_q"), a.bias)?,
            k_proj: self.biased(&b("attn_k"), a.bias)?,
            v_proj: self.biased(&b("attn_v"), a.bias)?,
            o_proj: self.biased(&b("attn_output"), a.out_bias)?,
            q_norm: a.qk_norm.map(|_: QkNorm| self.norm(&b("attn_q_norm.weight"))).transpose()?,
            k_norm: a.qk_norm.map(|_| self.norm(&b("attn_k_norm.weight"))).transpose()?,
        };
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

    fn parts(&mut self, l: usize, layer: &Layer) -> Result<Parts, String> {
        let b = |f: &str| format!("blk.{l}.{f}");
        let e = self.x.hidden;
        let around = if self.x.streams.is_some() {
            Around::Streams([self.streams(&b("hc_attn"), true)?, self.streams(&b("hc_ffn"), true)?])
        } else {
            Around::Norms([self.residual_norm(&b("attn_norm.weight"))?, self.residual_norm(&b(layer.ffn_norm))?])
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
        let ffn = match layer.ffn {
            FeedForward::Dense { .. } => Ffn::Dense(self.mlp(l, "")?),
            FeedForward::Routed { shared, route, .. } => Ffn::Routed {
                router: self.linear(&b("ffn_gate_inp.weight"))?,
                shared: shared.map(|_| self.mlp(l, "_shexp")).transpose()?,
                bias: route.biased.then(|| self.src.vector(&b("exp_probs_b.bias")).map(Param::from_tensor)).transpose()?,
                gate: shared.filter(|s| s.gated).map(|_| self.src.vector(&b("ffn_gate_inp_shexp.weight")).map(Param::from_tensor)).transpose()?,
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
        Ok(Parts { around, mix, ffn, ngram })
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

/// A graph being written.
struct Write<'a> {
    x: &'a Features,
    rope: Rope,
    g: Graph,
    s: Slots,
    /// Name nodes for the diagnostics (the trunk's only: the draft layer's
    /// would be taken for a trunk layer's).
    named: bool,
}

impl<'a> Write<'a> {
    fn new(x: &'a Features, rope: &Rope, modality: Modality) -> Self {
        let s = if x.streams.is_some() { Slots { res: 0, mix: 1, inp: 2, out: 3 } } else { Slots { res: 0, mix: 1, inp: 1, out: 1 } };
        Self { x, rope: rope.clone(), g: Graph::new(modality, x.hidden, x.vocab, x.eos.clone()), s, named: true }
    }

    fn push(&mut self, block: Block, inputs: &[Slot], output: Slot, tag: impl FnOnce() -> Tag) {
        let origin = if matches!(block, Block::Ffn(_)) { Origin::Partitioned { score: 1.0 } } else { Origin::Exact };
        let n = self.g.push(block, inputs, output, origin);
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
            Around::Norms(n) => self.quiet(Block::RmsNorm(n[side].clone()), &[s.res], s.inp),
            Around::Streams(hc) => {
                self.quiet(Block::HcMix(hc[side].clone()), &[s.res], s.mix);
                let e = self.x.hidden;
                self.push(Block::Narrow { start: 0, len: e }, &[s.mix], s.inp, || Tag::new(format!("hc_mixed-{li}")).occ(side));
            }
        }
    }

    /// A part's output back into the residual.
    fn leave(&mut self, side: usize, li: usize) {
        let s = self.s;
        match self.x.streams.map(|s| s.count) {
            None => self.push(Block::Add, &[s.res, s.out], s.res, || Tag::new(if side == 1 { format!("l_out-{li}") } else { String::new() })),
            Some(streams) => self.push(Block::HcCombine { streams }, &[s.res, s.out, s.mix], s.res, || {
                Tag::new(format!("{}-{li}", if side == 1 { "l_last" } else { "hc_combine" })).groups(streams)
            }),
        }
    }

    /// Layer `li` over the residual.
    fn layer(&mut self, li: usize, layer: &Layer, p: Parts, ffn: Block, ngram: Option<&Arc<PleInput>>) {
        let s = self.s;
        if let (Some(block), Some(input)) = (p.ngram, ngram) {
            let state = self.g.new_state(StateKind::Ple);
            let streams = self.x.streams.map_or(1, |s| s.count);
            let node = PleNode { block, input: Arc::clone(input), state, advance: true };
            self.push(Block::Ple(node), &[s.res], s.res, || Tag { ple_out: Some(li), ..Tag::new(format!("ple_out-{li}")).groups(streams) });
        }
        self.enter(&p.around, 0, li);
        let had = self.x.folded.as_ref().and_then(|f| Some(Folds { rot: f.rot.clone(), folds: *f.layers.get(li)? }));
        let (block, name) = match (p.mix, layer.mixer) {
            (Mix::Attention(attn, indexer), Mixer::Attention(a)) => {
                let state = self.g.new_state(StateKind::Kv);
                if let Some(indexer) = indexer {
                    let state = self.g.new_state(StateKind::Index);
                    self.quiet(Block::Indexer { indexer, state }, &[s.inp], s.inp);
                }
                let rope = Some(self.rope.clone());
                (Block::Attn { attn, kind: AttnKind::Causal, shape: a.shape, rope, output_gate: a.output_gate, state, had }, "attn_output")
            }
            (Mix::ShortConv(conv, kernel), _) => (Block::ShortConv { conv, kernel, state: self.g.new_state(StateKind::Conv) }, "block_out"),
            (Mix::DeltaNet(net), _) => {
                let cfg = self.x.delta.expect("a DeltaNet layer has a shape");
                (Block::Delta { net, cfg, state: self.g.new_state(StateKind::Delta), had }, "linear_attn_out")
            }
            (Mix::Attention(..), _) => unreachable!("parts follow the layer's features"),
        };
        // llama.cpp's names, which differ between the two residuals.
        let name = if self.x.streams.is_some() { name } else { "block_out" };
        self.push(block, &[s.inp], s.out, || Tag::new(format!("{name}-{li}")));
        self.leave(0, li);
        self.enter(&p.around, 1, li);
        self.push(ffn, &[s.inp], s.out, || Tag::new(format!("ffn_out-{li}")));
        self.leave(1, li);
    }

    /// From the residual to the logits. `tap`: a draft head reads the hidden
    /// state here.
    fn tail(mut self, last: Last, head: Option<Head>, tap: bool) -> Result<Graph, String> {
        let s = self.s;
        let end = match last {
            Last::Norm(n) => {
                self.quiet(Block::RmsNorm(n), &[s.res], s.res);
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
    Norm(RmsNorm),
    Streams(HyperConnection),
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
pub fn build(x: &Features, src: &mut dyn Weights) -> Result<Graph, String> {
    let mut r = Reader { x, src, host: crate::backend::cpu_device() };
    let embed = Embedding { weight: r.src.table("token_embd.weight")? };
    let mut parts = x.blocks().map(|(l, layer)| r.parts(l, layer)).collect::<Result<Vec<_>, _>>()?;
    let last = match x.streams {
        Some(_) => Last::Streams(r.streams("output_hc", false)?),
        None => {
            let mut n = r.residual_norm(x.out_norm)?;
            if head_divides(x) {
                n.gamma = Param::from_tensor(n.gamma.val().div_scalar(x.scales.logits));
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
            let input = MtpInput {
                eh_proj: r.linear(&b("eh_proj.weight"))?,
                enorm: r.norm(&b("enorm.weight"))?,
                hnorm: r.norm(&b("hnorm.weight"))?,
                streams: x.streams.map_or(1, |s| s.count),
                hidden: x.hidden,
            };
            let last = match x.streams {
                Some(_) => Last::Streams(r.streams(&b("hc_head"), false)?),
                None => Last::Norm(r.norm(&b("shared_head_norm.weight"))?),
            };
            Ok((input, last))
        })
        .transpose()?;
    let mut ffns = feed_forwards(x, &mut parts, r.src)?.into_iter();
    let mut parts = parts.into_iter();

    let modality = if head.is_some() { Modality::CausalLm } else { Modality::Encoder };
    let mut w = Write::new(x, &rope, modality);
    let s = w.s;
    match x.streams {
        None => w.quiet(Block::Embed(embed.clone()), &[], s.res),
        Some(_) => w.push(Block::Embed(embed.clone()), &[], s.inp, || Tag::new("model.input_embed")),
    }
    let first = if x.streams.is_some() { s.inp } else { s.res };
    if let Some(f) = x.folded.as_ref().filter(|f| f.table) {
        w.quiet(Block::Rotate { rot: f.rot.clone(), inverse: true }, &[first], first);
    }
    let table = x.scales.table / x.scales.part;
    if table.to_bits() != 1f32.to_bits() {
        w.quiet(Block::Scale(table), &[first], first);
    }
    if let Some(streams) = x.streams {
        w.quiet(Block::HcExpand { streams: streams.count }, &[s.inp], s.res);
    }
    for (li, layer) in x.layers.iter().enumerate() {
        let (p, f) = (parts.next().expect("one a block"), ffns.next().expect("one a block"));
        w.layer(li, layer, p, f, ngram.as_ref());
    }
    // The draft head: the trunk's, or its table as a matrix (a draft graph
    // has no token table to tie to).
    let shared = match &head {
        Some(Head::Linear(l)) => Some(l.clone()),
        Some(Head::Tied) if draft.is_some() => Some(crate::nn::linear_from(crate::nn::kquant::embed_table(&embed.weight).transpose(), None)),
        _ => None,
    };
    w.g.max_positions = x.max_positions;
    let mut g = w.tail(last, head, draft.is_some())?;
    if let (Some((input, last)), Some(layer)) = (draft, &x.draft) {
        let mut w = Write::new(x, &rope, Modality::CausalLm);
        w.named = false;
        w.quiet(Block::Features, &[], s.inp);
        w.quiet(Block::MtpInput(input), &[s.inp], s.res);
        let (p, f) = (parts.next().expect("the draft layer"), ffns.next().expect("the draft layer"));
        w.layer(trunk, layer, p, f, None);
        g.mtp = Some(Arc::new(w.tail(last, shared.map(Head::Linear), true)?));
    }
    Ok(g)
}

/// Every block's feed-forward node. The routed layers' experts are the rows
/// of one pool, each layer's shared expert one more unit of its row; the
/// dense ones become rows of another (the draft layer's of its own: the
/// trunk's rows are the graph's feed-forward nodes one to one).
fn feed_forwards(x: &Features, parts: &mut [Parts], src: &mut dyn Weights) -> Result<Vec<Block>, String> {
    let trunk = x.layers.len();
    let routed: Vec<usize> = x.blocks().filter(|(_, l)| matches!(l.ffn, FeedForward::Routed { .. })).map(|(l, _)| l).collect();
    let experts: Vec<usize> = x.blocks().filter_map(|(_, l)| if let FeedForward::Routed { experts, .. } = l.ffn { Some(experts) } else { None }).collect();
    let pool = match experts.first() {
        None => None,
        Some(&n) if experts.iter().any(|&m| m != n) => return Err(format!("routed layers of {experts:?} experts: one count is implemented (not {n} beside others)")),
        Some(&n) => {
            let rows = src.experts(&routed, n)?;
            let shared: Vec<SwiGluMlp> = routed.iter().filter_map(|&l| if let Ffn::Routed { shared: Some(m), .. } = &parts[l].ffn { Some(m.clone()) } else { None }).collect();
            Some(Arc::new(if shared.is_empty() {
                ExpertPool::new(rows)
            } else if shared.len() == rows.len() {
                super::moe::with_shared(rows, &shared)
            } else {
                return Err("some routed layers have a shared expert and others have none".into());
            }))
        }
    };
    let dense = |range: std::ops::Range<usize>| -> std::vec::IntoIter<PartFfn> {
        let (mut mlps, mut folds) = (Vec::new(), Vec::new());
        for l in range {
            if let Ffn::Dense(m) = &parts[l].ffn {
                let folded = x.folded.as_ref().and_then(|f| Some(Folds { rot: f.rot.clone(), folds: *f.layers.get(l)? }));
                folds.push(folded.map(|f| f.on(&m.gate_proj.weight.val().device())));
                mlps.push(m.clone());
            }
        }
        super::moe::convert_folded(&mlps, &folds).into_iter()
    };
    let mut rows = dense(0..trunk).chain(dense(trunk..parts.len()));
    parts
        .iter()
        .zip(x.blocks())
        .map(|(p, (l, layer))| match (&p.ffn, layer.ffn) {
            (Ffn::Dense(_), _) => Ok(Block::Ffn(rows.next().ok_or("one row a dense layer")?)),
            (Ffn::Routed { router, gate, bias, .. }, FeedForward::Routed { experts, top_k, route, .. }) => Ok(Block::Routed(RoutedFfn {
                router: router.clone(),
                n_experts: experts,
                top_k,
                route: Gate { score: route.score, renormalize: route.renormalize, bias: bias.clone() },
                pool: Arc::clone(pool.as_ref().ok_or("routed layers have a pool")?),
                layer: routed.iter().position(|&r| r == l).ok_or("a routed layer")?,
                shared_gate: gate.clone(),
            })),
            _ => Err("parts follow the layer's features".into()),
        })
        .collect()
}
