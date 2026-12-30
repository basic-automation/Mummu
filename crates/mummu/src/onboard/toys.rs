//! Small models of made-up weights, one for each combination of features the
//! loader knows, for tests across the crate: built directly ([`Toy::graph`])
//! or written as a GGUF and loaded like any other ([`Toy::file`]).

use burn::tensor::Device;

use super::arch::RopePairs;
use super::features::{AltUp, Attention, Caps, Chosen, Features, LayerRows, Learned, NormKind, StemConv, FeedForward, Indexer, Layer, Mixer, Ngram, Output, QkNorm, Rotary, Route, Scales, SharedExpert, Streams, Ungated};
use super::ir::Graph;
use super::weights::Made;
use crate::nn::ple::PleHash;
use crate::nn::{Activation, GatedDeltaNetConfig, GdnGate, GdnL2, HeadShape, Score};

/// A toy's hidden width: two heads of 32.
pub const HIDDEN: usize = 64;
pub const VOCAB: usize = 96;

/// A toy model. [`Self::name`] is its features' (set by [`Self::all`]).
#[derive(Clone)]
pub struct Toy {
    pub name: &'static str,
    /// Its `general.architecture` when written as a file.
    pub arch: &'static str,
    pub x: Features,
}

const fn attention(qk_norm: Option<QkNorm>) -> Attention {
    Attention {
        shape: HeadShape { num_heads: 2, num_kv_heads: 1, head_dim: 32 },
        bias: false,
        k_bias: false,
        out_bias: false,
        qk_norm,
        output_gate: false,
        indexer: None,
        window: None,
        local: false,
        lender: None,
        normed_values: false,
        rope: true,
    }
}

const fn layer(mixer: Mixer, ffn: FeedForward) -> Layer {
    Layer { mixer, cross: None, ffn, attn_norm: "attn_norm.weight", ffn_norm: "ffn_norm.weight", twice: false, after: false, beside: false, scaled: false, ngram: None }
}

const SOFTMAX: Route = Route { score: Score::Softmax, renormalize: true, weighted: true, biased: false, scaled: false };

const fn routed(shared: Option<SharedExpert>) -> FeedForward {
    FeedForward::Routed { width: 32, experts: 4, top_k: 2, by: Chosen::Router(SOFTMAX), act: Activation::Silu, shared, ungated: None, beside: None }
}

const EXPERTS: FeedForward = routed(None);

const SHARED: Option<SharedExpert> = Some(SharedExpert { width: 32, count: 1, gated: true });

/// The tokens a layer of [`Toy::windowed`] sees.
pub const WINDOW: usize = 5;

/// What [`Toy::scaled`] multiplies attention scores by.
const SCORES: f32 = 0.125;

/// The n-gram hash of a toy that mixes one in: two heads an order.
fn hash() -> PleHash {
    PleHash::new(3, 1, vec![7, 11, 13], vec![31, 37], vec![0, 31], 1).expect("a small hash")
}

impl Toy {
    fn new(arch: &'static str, layers: Vec<Layer>) -> Self {
        let x = Features {
            hidden: HIDDEN,
            vocab: VOCAB,
            table: HIDDEN,
            stem: Vec::new(),
            norm: NormKind::Rms,
            eps: f64::from(1e-6f32),
            post: false,
            causal: true,
            positions: None,
            types: None,
            emb_normed: false,
            given: false,
            rope: Rotary { theta: 1e4, dim: 32, pairs: RopePairs::Halves, divide: None, stored: false, gain: 1.0, stretch: None, query_temp: None },
            local: None,
            scales: Scales::NONE,
            caps: Caps::default(),
            layers,
            passes: 1,
            draft: None,
            drafts: 0,
            streams: None,
            altup: None,
            layer_rows: None,
            delta: None,
            output: Output::Head,
            out_norm: Some("output_norm.weight"),
            folded: None,
            eos: vec![0],
            max_positions: Some(512),
            expert_widths: Vec::new(),
            down_blocks: Vec::new(),
        };
        Self { name: "", arch, x }
    }

    /// Attention with biases.
    pub fn plain() -> Self {
        Self::new("qwen2", vec![layer(Mixer::Attention(Attention { bias: true, k_bias: true, ..attention(None) }), EXPERTS); 2])
    }

    /// Attention with per-head q/k norms, the table as the head.
    pub fn tied() -> Self {
        let mut t = Self::new("qwen3", vec![layer(Mixer::Attention(attention(Some(QkNorm::Head))), EXPERTS); 2]);
        t.x.output = Output::Tied;
        t
    }

    /// A short convolution, then attention.
    pub fn conv() -> Self {
        let attn = Mixer::Attention(attention(Some(QkNorm::Head)));
        let mut t = Self::new("lfm2", vec![layer(Mixer::ShortConv { kernel: 3 }, EXPERTS), layer(attn, EXPERTS)]);
        t.x.output = Output::Tied;
        t.x.out_norm = Some("token_embd_norm.weight");
        t
    }

    /// Routed experts, q/k norms over the projection.
    pub fn routed() -> Self {
        let ffn = FeedForward::Routed { width: 32, experts: 4, top_k: 2, by: Chosen::Router(Route { renormalize: false, ..SOFTMAX }), act: Activation::Silu, shared: None, ungated: None, beside: None };
        Self::new("olmoe", vec![layer(Mixer::Attention(attention(Some(QkNorm::Projection))), ffn); 2])
    }

    fn hybrid(arch: &'static str, ffn: FeedForward, gate: GdnGate) -> Self {
        let attn = Mixer::Attention(Attention { output_gate: true, ..attention(Some(QkNorm::Head)) });
        let kinds = [Mixer::DeltaNet, attn];
        let mut t = Self::new(arch, kinds.map(|m| Layer { ffn_norm: "post_attention_norm.weight", ..layer(m, ffn) }).to_vec());
        t.x.rope.dim = 16;
        t.x.delta = Some(GatedDeltaNetConfig {
            hidden_size: HIDDEN,
            conv_kernel: 4,
            d_inner: 128,
            d_state: 32,
            n_k_heads: 2,
            n_v_heads: 4,
            eps: t.x.eps,
            gate,
            l2: GdnL2::AddEps,
        });
        t
    }

    /// `DeltaNet`, then gated attention with partial rotation.
    pub fn delta() -> Self {
        let mut t = Self::hybrid("qwen35", EXPERTS, GdnGate::Silu);
        t.x.output = Output::Tied;
        t
    }

    /// The same with a draft layer.
    pub fn delta_draft() -> Self {
        Self::delta().drafting()
    }

    /// Routed layers with a gated shared expert, and a draft layer.
    pub fn delta_routed_draft() -> Self {
        Self::hybrid("qwen35moe", routed(SHARED), GdnGate::Silu).drafting()
    }

    /// Everything at once: residual streams, an n-gram embedding, a sparse
    /// indexer, routed layers and a draft layer.
    pub fn streams() -> Self {
        let mut t = Self::hybrid("qwen4exp", routed(SHARED), GdnGate::Sigmoid);
        t.x.streams = Some(Streams { count: 2, rank: 16 });
        t.x.out_norm = Some("output_norm.weight");
        for l in &mut t.x.layers {
            if let Mixer::Attention(a) = &mut l.mixer {
                a.indexer = Some(Indexer { heads: 2, dim: 16, top_k: 6, ratio: 2 });
            }
        }
        t.x.layers.insert(1, Layer { ngram: Some(Ngram { width: 32, kernel: 4, dilation: 3 }), ..t.x.layers[0] });
        t.x.eos.push(1);
        t.drafting()
    }

    /// Layers no one family mixes: short conv, `DeltaNet` and attention, with
    /// and without a shared expert, which has no gate.
    pub fn mixture() -> Self {
        let mut t = Self::hybrid("nobody", EXPERTS, GdnGate::Silu);
        let shared = Some(SharedExpert { width: 32, count: 1, gated: false });
        t.x.layers.insert(0, layer(Mixer::ShortConv { kernel: 3 }, routed(shared)));
        t.x.layers.push(layer(Mixer::Attention(attention(None)), routed(shared)));
        t
    }

    /// Experts scored each on its own, with a bias on the choice; the rotation's divisors in the file.
    pub fn biased() -> Self {
        let ffn = FeedForward::Routed { width: 32, experts: 4, top_k: 2, by: Chosen::Router(Route { score: Score::Sigmoid, renormalize: true, weighted: true, biased: true, scaled: false }), act: Activation::Silu, shared: None, ungated: None, beside: None };
        let attn = Mixer::Attention(attention(Some(QkNorm::Head)));
        let mut t = Self::new("lfm2moe", vec![layer(Mixer::ShortConv { kernel: 3 }, ffn), layer(attn, ffn)]);
        t.x.rope.stored = true;
        t
    }

    /// Constants on the table, the parts, the attention scores and the
    /// logits.
    pub fn scaled() -> Self {
        let mut t = Self::new("somebody", vec![layer(Mixer::Attention(attention(None)), EXPERTS); 2]);
        t.x.scales = Scales { table: 12.0, part: 0.25, logits: 8.0 };
        t.x.rope.gain = (SCORES * 32f32.sqrt()).sqrt();
        t.x.output = Output::Tied;
        t
    }

    /// Layers that see the last [`WINDOW`] tokens and turn at a base of their
    /// own, every third the whole text; parts normed on both sides,
    /// scaled rows, capped logits, two key/value heads.
    pub fn windowed() -> Self {
        let mut attn = attention(Some(QkNorm::Head));
        attn.shape.num_kv_heads = 2;
        let near = Attention { window: Some(WINDOW), local: true, ..attn };
        let mut t = Self::new("gemma3", [near, near, attn, near].map(|a| Layer { twice: true, ..layer(Mixer::Attention(a), EXPERTS) }).to_vec());
        #[allow(clippy::cast_precision_loss)]
        let rows = (HIDDEN as f32).sqrt();
        t.x.scales.table = rows;
        t.x.caps.logits = Some(30.0);
        t.x.local = Some(t.x.rope.clone());
        t.x.rope.theta = 1e6;
        t.x.output = Output::Tied;
        t
    }

    /// [`Self::windowed`] read both ways as an encoder: Gemma's embedding
    /// model, its windows reaching half their width either side, hidden
    /// states out and no head.
    pub fn embedding() -> Self {
        let mut t = Self { arch: "gemma-embedding", ..Self::windowed() };
        t.x.causal = false;
        t.x.output = Output::Hidden;
        t.x.caps.logits = None;
        for l in &mut t.x.layers {
            if let FeedForward::Routed { act, .. } = &mut l.ffn {
                *act = Activation::GeluTanh;
            }
        }
        t.endless()
    }

    /// The same with bounded scores, no norms on q and k, one rotation, and
    /// every other layer over the whole text.
    pub fn capped() -> Self {
        let mut t = Self { arch: "gemma2", ..Self::windowed() };
        for (l, layer) in t.x.layers.iter_mut().enumerate() {
            if let Mixer::Attention(a) = &mut layer.mixer {
                (a.qk_norm, a.local, a.window) = (None, false, (l % 2 == 0).then_some(WINDOW));
            }
        }
        t.x.caps.scores = Some(1.5);
        t.x.local = None;
        t.x.rope.theta = 1e4;
        t
    }

    /// Windowed, its last three layers over the keys and values two before
    /// them made; heads half as wide under a window, values normed, scores
    /// as they are, stored divisors on the wide heads' rotation, rows of
    /// their own for every layer, whose output is scaled.
    pub fn borrowing() -> Self {
        let mut t = Self { arch: "gemma4", ..Self::windowed() };
        let far = Attention { shape: HeadShape { num_heads: 2, num_kv_heads: 1, head_dim: 32 }, window: None, local: false, normed_values: true, ..attention(Some(QkNorm::Head)) };
        let near = Attention { shape: HeadShape { head_dim: 16, ..far.shape }, window: Some(WINDOW), local: true, ..far };
        let of = |a: Attention, lender| Layer { twice: true, scaled: true, ..layer(Mixer::Attention(Attention { lender, ..a }), EXPERTS) };
        t.x.layers = vec![of(near, None), of(far, None), of(near, None), of(near, Some(2)), of(far, Some(1)), of(near, Some(2))];
        #[allow(clippy::cast_precision_loss)]
        let root = |d: usize| (d as f32).sqrt().sqrt();
        t.x.rope.stored = true;
        t.x.rope.gain = root(32);
        t.x.local = Some(Rotary { theta: 1e4, dim: 16, stored: false, gain: root(16), ..t.x.rope.clone() });
        t.x.layer_rows = Some(LayerRows { width: 8, act: Activation::GeluTanh });
        t
    }

    /// Alternating updates over four streams with a low-rank path, rows
    /// of their own for every layer, windowed and borrowing keys and
    /// values: a converted Gemma 3n in miniature.
    pub fn altup() -> Self {
        let mut t = Self::borrowing().gelu();
        t.arch = "gemma3n";
        t.x.altup = Some(AltUp { inputs: 4, active: 0, laurel_rank: 8 });
        t
    }

    /// Gemma 4's mixture: a dense gated part beside the routed experts in
    /// every layer, each on its own norms, the router scaled and reading
    /// the residual, the experts in one fused gate/up bank.
    pub fn gemma4_mixture() -> Self {
        let mut t = Self::borrowing();
        t.x.layer_rows = None;
        for layer in &mut t.x.layers {
            layer.ffn = FeedForward::Routed {
                width: 32,
                experts: 4,
                top_k: 2,
                by: Chosen::Router(Route { scaled: true, ..SOFTMAX }),
                act: Activation::GeluTanh,
                shared: None,
                ungated: None,
                beside: Some(48),
            };
        }
        t
    }

    /// Every fourth layer without rotary positions, as SmolLM3's are;
    /// the header does not say so.
    pub fn no_rope() -> Self {
        let attn = attention(Some(QkNorm::Head));
        let layers = (0..8).map(|l| layer(Mixer::Attention(Attention { rope: (l + 1) % 4 != 0, ..attn }), EXPERTS)).collect();
        let mut t = Self::new("smollm3", layers);
        t.x.output = Output::Tied;
        t
    }

    /// Three windowed layers that turn, then one over the whole text
    /// that does not, norms on the parts' outputs alone: EXAONE 4's
    /// hybrid size.
    pub fn hybrid_no_rope() -> Self {
        let attn = attention(Some(QkNorm::Head));
        let near = Attention { window: Some(WINDOW), ..attn };
        let far = Attention { rope: false, ..attn };
        let layers = [near, near, near, far].map(|a| Layer { after: true, attn_norm: "attn_post_norm.weight", ffn_norm: "ffn_post_norm.weight", ..layer(Mixer::Attention(a), EXPERTS) }).to_vec();
        Self::new("exaone4", layers)
    }

    /// Attention beside the feed-forward part over one shared norm:
    /// three windowed layers that turn, then one over the whole text
    /// that does not, norms with a bias, logits scaled down.
    pub fn beside() -> Self {
        let attn = attention(None);
        let near = Attention { window: Some(WINDOW), ..attn };
        let far = Attention { rope: false, ..attn };
        let layers = [near, near, near, far].map(|a| Layer { beside: true, ffn_norm: "attn_norm.weight", ..layer(Mixer::Attention(a), EXPERTS) }).to_vec();
        let mut t = Self::new("cohere2", layers);
        t.x.norm = NormKind::Layer;
        t.x.eps = f64::from(1e-5f32);
        // The header's 0.0625 multiplies; the divisor it stands for.
        t.x.scales.logits = 16.0;
        t.x.output = Output::Tied;
        t
    }

    /// Layers over learned positions: norms with a bias.
    fn learned(arch: &'static str, attn: Attention, positions: Learned) -> Self {
        let mut t = Self::new(arch, vec![layer(Mixer::Attention(attn), EXPERTS); 2]);
        t.x.norm = NormKind::Layer;
        t.x.positions = Some(positions);
        t.x.max_positions = Some(positions.rows);
        t
    }

    /// A rotary sentence encoder (nomic-bert): attention both ways over
    /// turned queries and keys, no learned positions, token-type rows and
    /// an embedding norm beside the table, every part normed after it joins
    /// the residual, gated experts.
    pub fn rotary_encoder() -> Self {
        let mut t = Self::new("nomic-bert", vec![layer(Mixer::Attention(attention(None)), EXPERTS); 2]);
        t.x.norm = NormKind::Layer;
        t.x.eps = f64::from(1e-12f32);
        t.x.post = true;
        t.x.causal = false;
        t.x.types = Some(2);
        t.x.emb_normed = true;
        t.x.rope.theta = 1_000.0;
        t.x.out_norm = None;
        t.x.output = Output::Hidden;
        for l in &mut t.x.layers {
            (l.attn_norm, l.ffn_norm) = ("attn_output_norm.weight", "layer_output_norm.weight");
        }
        t.endless()
    }

    /// A sentence encoder: attention both ways, every part normed after it
    /// joins the residual, kinds of segments.
    pub fn sentence() -> Self {
        let attn = Attention { bias: true, k_bias: true, out_bias: true, ..attention(None) };
        let mut t = Self::learned("bert", attn, Learned { rows: 32 });
        t.x.types = Some(2);
        t.x.emb_normed = true;
        t.x.post = true;
        t.x.causal = false;
        t.x.out_norm = None;
        t.x.output = Output::Hidden;
        for l in &mut t.x.layers {
            (l.attn_norm, l.ffn_norm) = ("attn_output_norm.weight", "layer_output_norm.weight");
        }
        t.endless()
    }

    /// The same with narrow rows, and one layer run three times.
    pub fn shared() -> Self {
        let mut t = Self::sentence();
        t.arch = "albert";
        t.x.table = 16;
        t.x.layers.truncate(1);
        t.x.passes = 3;
        t
    }

    /// [`Self::shared`] with experts without a gate (and an expert every
    /// token runs) in its one layer: PL-BERT's feed-forward part as a voice
    /// model's file holds it. One router chooses at every pass, from that
    /// pass's input; `widths` add up to 64.
    pub fn shared_ungated(top_k: usize, widths: &[usize]) -> Self {
        let mut t = Self::shared();
        t.x.layers[0].ffn = FeedForward::Routed {
            width: widths.iter().sum(),
            experts: widths.len(),
            top_k,
            by: Chosen::Router(Route { weighted: false, ..SOFTMAX }),
            act: Activation::Gelu,
            shared: Some(SharedExpert { width: 12, count: 1, gated: false }),
            ungated: Some(Ungated { up_bias: true, down_bias: true, router_bias: false, shared_bias: true }), beside: None,
        };
        t.x.expert_widths = vec![widths.to_vec()];
        t
    }

    /// Both halves of an encoder-decoder: frames through a stem of
    /// convolutions, and a causal decoder that attends to what comes out.
    pub fn halves() -> [Self; 2] {
        let attn = Attention { bias: true, out_bias: true, ..attention(None) };
        let half = |rows| Self::learned("whisper", attn, Learned { rows });
        let (mut enc, mut dec) = (half(16), half(32));
        enc.x.vocab = 0;
        enc.x.stem = vec![StemConv { kernel: 3, inp: 8, out: HIDDEN, stride: 1 }, StemConv { kernel: 3, inp: HIDDEN, out: HIDDEN, stride: 2 }];
        enc.x.causal = false;
        enc.x.output = Output::Hidden;
        dec.x.output = Output::Tied;
        dec.x.layers.iter_mut().for_each(|l| l.cross = Some(attn));
        [enc, dec]
    }

    /// Every `n` layers run the experts the first of them chooses.
    fn blocks_of(mut self, n: usize) -> Self {
        for (l, layer) in self.x.layers.iter_mut().chain(&mut self.x.draft).enumerate() {
            if let FeedForward::Routed { by, .. } = &mut layer.ffn
                && l % n != 0
            {
                *by = Chosen::Block { leader: l - l % n };
            }
        }
        self
    }

    /// `GELU`'s tanh form on the gate of every expert.
    fn gelu(mut self) -> Self {
        for l in self.x.layers.iter_mut().chain(&mut self.x.draft) {
            if let FeedForward::Routed { act, .. } = &mut l.ffn {
                *act = Activation::GeluTanh;
            }
        }
        self
    }

    /// An expert without a gate beside every layer's routed ones.
    fn sharing(mut self) -> Self {
        for l in self.x.layers.iter_mut().chain(&mut self.x.draft) {
            if let FeedForward::Routed { shared, .. } = &mut l.ffn {
                *shared = Some(SharedExpert { width: 64, count: 1, gated: false });
            }
        }
        self
    }

    /// Two blocks of two layers, `SiLU`.
    pub fn pairs() -> Self {
        let mut t = Self::tied();
        t.x.layers.extend(t.x.layers.clone());
        t.blocks_of(2)
    }

    /// One choice for the whole trunk, `SiLU`; the draft layer has a router
    /// of its own.
    pub fn one_choice() -> Self {
        Self::hybrid("qwen35moe", routed(SHARED), GdnGate::Silu).drafting().blocks_of(2)
    }

    /// A router a layer, `GELU`.
    pub fn gelu_routed() -> Self {
        Self::tied().sharing().gelu()
    }

    /// Two layers a choice, `GELU`, over windows.
    pub fn gelu_pairs() -> Self {
        Self::windowed().gelu().blocks_of(2)
    }

    /// One choice for every layer, `GELU`, an always-on expert beside each:
    /// what the converter writes.
    pub fn converted() -> Self {
        Self::windowed().sharing().gelu().blocks_of(4)
    }

    /// Two layers a choice where the last layers keep no keys: the choice is
    /// made ahead of them, for more rows than they are given.
    pub fn gelu_borrowing() -> Self {
        Self::borrowing().gelu().blocks_of(2)
    }

    /// Experts end to end with a gate at widths of their own, the router
    /// only choosing and an always-on expert beside them: layout v3, what
    /// the converter writes a dense model as. Widths add up to 64 a layer.
    pub fn end_to_end() -> Self {
        let ffn = FeedForward::Routed {
            width: 64,
            experts: 4,
            top_k: 2,
            by: Chosen::Router(Route { renormalize: false, weighted: false, ..SOFTMAX }),
            act: Activation::Silu,
            shared: Some(SharedExpert { width: 12, gated: false, count: 1 }),
            ungated: None,
            beside: None,
        };
        let mut t = Self::new("qwen3", vec![layer(Mixer::Attention(attention(Some(QkNorm::Head))), ffn); 2]);
        t.x.expert_widths = vec![vec![8, 16, 24, 16], vec![24, 8, 4, 28]];
        t
    }

    /// Experts without a gate, as Whisper's and ALBERT's feed-forward parts
    /// split: exact `GELU` between two matrices with biases, the units of a
    /// layer stored expert after expert at widths of their own, a bias on the
    /// router and on the output, and an expert without a gate every token
    /// runs (of another width in each layer). The router picks `top_k` of
    /// four.
    pub fn ungated(top_k: usize) -> Self {
        let ffn = |width, shared| FeedForward::Routed {
            width,
            experts: 4,
            top_k,
            by: Chosen::Router(Route { weighted: false, ..SOFTMAX }),
            act: Activation::Gelu,
            shared: Some(SharedExpert { width: shared, count: 1, gated: false }),
            ungated: Some(Ungated { up_bias: true, down_bias: true, router_bias: true, shared_bias: true }), beside: None,
        };
        let attn = Mixer::Attention(attention(Some(QkNorm::Head)));
        let mut t = Self::new("qwen3", vec![layer(attn, ffn(64, 20)), layer(attn, ffn(48, 12))]);
        t.x.output = Output::Tied;
        t.x.expert_widths = vec![vec![8, 16, 24, 16], vec![24, 8, 4, 12]];
        t
    }

    /// [`Self::ungated`] with three experts every token runs in each layer,
    /// 24 units between them: the header's count says how the part divides.
    pub fn shared_many(top_k: usize) -> Self {
        let mut t = Self::ungated(top_k);
        for l in &mut t.x.layers {
            if let FeedForward::Routed { shared, .. } = &mut l.ffn {
                *shared = Some(SharedExpert { width: 24, count: 3, gated: false });
            }
        }
        t
    }

    /// Layers that share a router or have another gate than `SiLU`.
    pub fn shared_choices() -> Vec<Self> {
        Self::all().into_iter().skip_while(|t| t.name != "pairs").collect()
    }

    /// A draft layer shaped like the last one.
    fn drafting(mut self) -> Self {
        let last = *self.x.layers.last().expect("a layer");
        self.x.draft = Some(last);
        self.x.drafts = 1;
        self
    }

    /// One of each.
    pub fn all() -> Vec<Self> {
        let all: [(&str, fn() -> Self); 25] = [
            ("plain", Self::plain),
            ("tied", Self::tied),
            ("conv", Self::conv),
            ("routed", Self::routed),
            ("delta", Self::delta),
            ("delta_draft", Self::delta_draft),
            ("delta_routed_draft", Self::delta_routed_draft),
            ("streams", Self::streams),
            ("mixture", Self::mixture),
            ("biased", Self::biased),
            ("scaled", Self::scaled),
            ("windowed", Self::windowed),
            ("capped", Self::capped),
            ("borrowing", Self::borrowing),
            ("gemma4_mixture", Self::gemma4_mixture),
            ("pairs", Self::pairs),
            ("one_choice", Self::one_choice),
            ("gelu_routed", Self::gelu_routed),
            ("gelu_pairs", Self::gelu_pairs),
            ("converted", Self::converted),
            ("gelu_borrowing", Self::gelu_borrowing),
            ("altup", Self::altup),
            ("no_rope", Self::no_rope),
            ("hybrid_no_rope", Self::hybrid_no_rope),
            ("beside", Self::beside),
        ];
        all.into_iter().map(|(name, make)| Self { name, ..make() }).collect()
    }

    pub fn weights(&self, device: &Device) -> Made {
        Made::new(&self.x, device, self.x.layers.iter().any(|l| l.ngram.is_some()).then(hash))
    }

    /// The model on `device`.
    pub fn graph(&self, device: &Device) -> Graph {
        super::build::build(&self.x, &mut self.weights(device)).expect("a toy builds")
    }

    /// With feed-forward parts wide enough that their matrices are worth
    /// packing.
    pub fn wide(mut self) -> Self {
        for l in self.x.layers.iter_mut().chain(&mut self.x.draft) {
            match &mut l.ffn {
                FeedForward::Unrouted { width } | FeedForward::Tower { width, .. } | FeedForward::Routed { width, .. } => *width = 1024,
            }
        }
        self
    }

    /// The same model with the feed-forward part of a dense one in every
    /// layer: what no loader may take.
    #[cfg(test)]
    pub fn dense(mut self) -> Self {
        for l in self.x.layers.iter_mut().chain(&mut self.x.draft) {
            l.ffn = FeedForward::Unrouted { width: 128 };
        }
        self
    }

    /// [`Self::dense`] with two matrices a layer, as older encoders have.
    #[cfg(test)]
    pub fn plain_dense(mut self) -> Self {
        for l in self.x.layers.iter_mut().chain(&mut self.x.draft) {
            l.ffn = FeedForward::Tower { width: 128, act: Activation::Gelu, bias: true };
        }
        self
    }

    /// Without a token that ends an answer.
    pub fn endless(mut self) -> Self {
        self.x.eos.clear();
        self
    }

    #[cfg(test)]
    pub fn header(&self) -> crate::gguf::tests::TestGguf {
        let x = &self.x;
        let k = |s: &str| format!("{}.{s}", self.arch);
        let n = |v: usize| u32::try_from(v).expect("a toy's size");
        let kv = |l: &Layer| if let Mixer::Attention(a) = l.mixer { i32::try_from(a.shape.num_kv_heads).expect("small") } else { 0 };
        let kv: Vec<i32> = x.blocks().map(|(_, l)| kv(l)).collect();
        #[allow(clippy::cast_possible_truncation)]
        let mut g = crate::gguf::tests::TestGguf::new()
            .kv_str("general.architecture", self.arch)
            .kv_u32(&k("block_count"), n(x.layers.len() * x.passes + x.drafts))
            .kv_u32(&k("embedding_length"), n(x.hidden))
            .kv_u32(&k("attention.head_count"), 2)
            .kv_u32(&k("attention.key_length"), 32)
            .kv_u32(&k("attention.value_length"), 32)
            .kv_u32(&k("context_length"), n(x.max_positions.unwrap_or(512)))
            .kv_f32(&k(if x.norm == NormKind::Rms { "attention.layer_norm_rms_epsilon" } else { "attention.layer_norm_epsilon" }), x.eps as f32)
            .kv_f32(&k("rope.freq_base"), x.rope.theta)
            .kv_u32(&k("rope.dimension_count"), n(x.rope.dim));
        if let Some(width) = x.layers.iter().find_map(|l| if let FeedForward::Unrouted { width } = l.ffn { Some(width) } else { None }) {
            g = g.kv_u32(&k("feed_forward_length"), n(width));
        }
        if let Some(&e) = x.eos.first() {
            g = g.kv_u32("tokenizer.ggml.eos_token_id", e);
        }
        g = if x.layers.iter().any(|l| matches!(l.mixer, Mixer::ShortConv { .. })) {
            g.kv_i32_array(&k("attention.head_count_kv"), &kv).kv_u32(&k("shortconv.l_cache"), 3)
        } else {
            g.kv_u32(&k("attention.head_count_kv"), u32::try_from(kv.iter().copied().max().unwrap_or(1).max(1)).expect("small"))
        };
        if let Some(d) = x.delta {
            for (key, v) in
                [("conv_kernel", d.conv_kernel), ("inner_size", d.d_inner), ("state_size", d.d_state), ("group_count", d.n_k_heads), ("time_step_rank", d.n_v_heads)]
            {
                g = g.kv_u32(&k(&format!("ssm.{key}")), n(v));
            }
            let every = x.layers.iter().position(|l| matches!(l.mixer, Mixer::Attention(_))).map_or(1, |i| i + 1);
            g = g.kv_u32(&k("full_attention_interval"), n(every));
        }
        if let Some((width, experts, top_k)) = x.layers.iter().find_map(|l| if let FeedForward::Routed { width, experts, top_k, .. } = l.ffn { Some((width, experts, top_k)) } else { None }) {
            // The always-on part's width, where every layer's is the same.
            let shared: Vec<usize> = x.layers.iter().filter_map(|l| if let FeedForward::Routed { shared: Some(s), .. } = l.ffn { Some(s.width) } else { None }).collect();
            let shared = shared.first().filter(|w| shared.iter().all(|o| o == *w)).copied().unwrap_or(width);
            g = g.kv_u32(&k("expert_count"), n(experts)).kv_u32(&k("expert_used_count"), n(top_k));
            g = g.kv_u32(&k("expert_feed_forward_length"), n(width)).kv_u32(&k("expert_shared_feed_forward_length"), n(shared));
        }
        // What the family has is not said again.
        let act = x.layers.iter().find_map(|l| if let FeedForward::Routed { act, .. } = l.ffn { Some(act) } else { None }).unwrap_or(Activation::Silu);
        let ungated = x.layers.iter().any(|l| matches!(l.ffn, FeedForward::Routed { ungated: Some(_), .. }));
        if super::arch::facts(self.arch).gate != act || ungated {
            g = g.kv_str(&k("feed_forward.activation"), match act {
                Activation::Silu => "silu",
                Activation::Gelu => "gelu",
                _ => "gelu_pytorch_tanh",
            });
        }
        if x.expert_widths.iter().any(|w| !w.is_empty()) {
            let all: Vec<i32> = x.expert_widths.iter().flatten().map(|&w| i32::try_from(w).expect("small")).collect();
            g = g.kv_i32_array(&k("expert_feed_forward_lengths"), &all);
        }
        if x.layers.iter().any(|l| matches!(l.ffn, FeedForward::Routed { by: Chosen::Router(r), ungated: None, .. } if !r.weighted)) {
            g = g.kv_bool(&k("expert_selection_only"), true);
        }
        if let Some(count) = x.layers.iter().find_map(|l| if let FeedForward::Routed { shared: Some(s), .. } = l.ffn { Some(s.count) } else { None }) {
            g = g.kv_u32(&k("expert_shared_count"), n(count));
        }
        let leader = |l: &Layer| if let FeedForward::Routed { by: Chosen::Block { leader }, .. } = l.ffn { Some(leader) } else { None };
        let block = 1 + x.layers.iter().filter(|l| leader(l) == Some(0)).count();
        if block > 1 {
            g = g.kv_u32(&k("expert_route_block"), n(block));
        }
        if x.layers.iter().any(|l| matches!(l.ffn, FeedForward::Routed { by: Chosen::Router(Route { score: Score::Sigmoid, .. }), .. })) {
            g = g.kv_u32(&k("expert_gating_func"), 2);
        }
        if let Some(w) = x.layers.iter().find_map(|l| if let Mixer::Attention(a) = l.mixer { a.window } else { None }) {
            // The last of so many in a row reads the whole text.
            let every = x.layers.iter().position(|l| matches!(l.mixer, Mixer::Attention(a) if a.window.is_none())).map_or(0, |i| i + 1);
            g = g.kv_u32(&k("attention.sliding_window"), n(w));
            let own = |l: &Layer| matches!(l.mixer, Mixer::Attention(Attention { lender: None, .. }));
            let shared = x.layers.iter().filter(|l| !own(l)).count();
            g = if shared > 0 {
                let near: Vec<i32> = x.layers.iter().map(|l| i32::from(matches!(l.mixer, Mixer::Attention(Attention { window: Some(_), .. })))).collect();
                g.kv_u32(&k("attention.shared_kv_layers"), n(shared)).kv_i32_array(&k("attention.sliding_window_pattern"), &near)
            } else {
                g.kv_u32(&k("attention.sliding_window_pattern"), n(every))
            };
        }
        if let Some(l) = x.local.as_ref().filter(|l| l.dim != x.rope.dim) {
            g = ["attention.key_length_swa", "attention.value_length_swa", "rope.dimension_count_swa"].into_iter().fold(g, |g, f| g.kv_u32(&k(f), n(l.dim)));
        }
        if let Some(r) = x.layer_rows {
            g = g.kv_u32(&k("embedding_length_per_layer_input"), n(r.width));
        }
        if let Some(a) = x.altup {
            g = g.kv_u32(&k("altup.num_inputs"), n(a.inputs)).kv_u32(&k("altup.active_idx"), n(a.active));
        }
        if let Some(cap) = x.caps.scores {
            g = g.kv_f32(&k("attn_logit_softcapping"), cap);
        }
        if let Some(cap) = x.caps.logits {
            g = g.kv_f32(&k("final_logit_softcapping"), cap);
        }
        if x.scales != Scales::NONE {
            let logits = if super::arch::facts(self.arch).logits_scaled { 1.0 / x.scales.logits } else { x.scales.logits };
            g = g.kv_f32(&k("embedding_scale"), x.scales.table).kv_f32(&k("residual_scale"), x.scales.part).kv_f32(&k("logit_scale"), logits);
            if x.scales.part.to_bits() != 1f32.to_bits() {
                g = g.kv_f32(&k("attention.scale"), SCORES);
            }
        }
        if x.drafts > 0 {
            g = g.kv_u32(&k("nextn_predict_layers"), n(x.drafts));
        }
        if let Some(s) = x.streams {
            g = g.kv_u32(&k("hyper_connection.count"), n(s.count)).kv_u32(&k("hyper_connection.low_rank"), n(s.rank));
            g = g.kv_i32_array(&k("rope.dimension_sections"), &[3, 3, 2, 0]);
        }
        let ratio = |l: &Layer| if let Mixer::Attention(Attention { indexer: Some(i), .. }) = l.mixer { Some(i) } else { None };
        if let Some(i) = x.layers.iter().find_map(ratio) {
            g = g.kv_u32(&k("attention.indexer.head_count"), n(i.heads)).kv_u32(&k("attention.indexer.key_length"), n(i.dim)).kv_u32(&k("attention.indexer.top_k"), n(i.top_k));
            let all: Vec<i32> = x.blocks().map(|(_, l)| ratio(l).map_or(0, |i| i32::try_from(i.ratio).expect("small"))).collect();
            g = g.kv_i32_array(&k("attention.compress_ratios"), &all);
        }
        if let Some(l) = x.layers.iter().position(|l| l.ngram.is_some()) {
            let h = hash();
            let ints = |v: &[u64]| -> Vec<i32> { v.iter().map(|&v| i32::try_from(v).expect("small")).collect() };
            g = g
                .kv_i32_array(&k("ple.layers"), &[i32::try_from(l).expect("small")])
                .kv_u32(&k("ple.ngram_size"), n(h.ngram_size))
                .kv_u32(&k("ple.heads_per_ngram"), n(h.heads_per_ngram))
                .kv_u32(&k("ple.conv_kernel"), 4)
                .kv_u32(&k("embedding_length_per_layer_input"), 16)
                .kv_u32(&k("ple.eos_token_id"), h.eos)
                .kv_i32_array(&k("ple.layer_multipliers"), &ints(&h.multipliers))
                .kv_i32_array(&k("ple.head_offsets"), &ints(&h.head_offsets))
                .kv_i32_array(&k("ple.head_vocab_sizes"), &ints(&h.head_vocab_sizes));
        }
        g
    }

    /// Written as a GGUF in a directory of its own. `blocks`: matrices whose
    /// sides allow it are stored in `Q8_0` blocks, which run as stored.
    #[cfg(test)]
    pub fn file(&self, blocks: bool) -> Written {
        let made = self.weights(&crate::backend::cpu_device());
        let tensors = self.x.tensors().into_iter().map(|w| {
            let (dims, v) = made.stored(&w.name).expect("a toy's tensor");
            (w.name, dims, v)
        });
        write(self.header(), tensors, blocks)
    }
}

/// A toy without a stop token, its static step kept on: what the drivers of a
/// server are tested over.
#[must_use]
pub fn served(device: &Device) -> Graph {
    let g = Toy::tied().endless().graph(device);
    g.static_on.store(true, std::sync::atomic::Ordering::Relaxed);
    g
}

/// A toy's file. Its directory, and whatever a test put beside the file, goes
/// with it: the suite writes about a hundred, and where `/tmp` is in memory
/// they stayed there until the machine ran out of it.
#[cfg(test)]
pub struct Written(std::path::PathBuf);

#[cfg(test)]
impl std::ops::Deref for Written {
    type Target = std::path::Path;
    fn deref(&self) -> &std::path::Path {
        &self.0
    }
}

#[cfg(test)]
impl Drop for Written {
    fn drop(&mut self) {
        if let Some(dir) = self.0.parent() {
            let _ = std::fs::remove_dir_all(dir);
        }
    }
}

/// The directory of a toy's file, for a test that writes a checkpoint there.
/// It goes when this does.
#[cfg(test)]
pub struct WrittenDir(Written);

#[cfg(test)]
impl Written {
    pub fn into_dir(self) -> WrittenDir {
        WrittenDir(self)
    }
}

#[cfg(test)]
impl std::ops::Deref for WrittenDir {
    type Target = std::path::Path;
    fn deref(&self) -> &std::path::Path {
        self.0.parent().expect("a toy's file is in a directory")
    }
}

/// `tensors` behind `header`, in a new directory.
#[cfg(test)]
pub fn write(mut header: crate::gguf::tests::TestGguf, tensors: impl IntoIterator<Item = (String, Vec<u64>, Vec<f32>)>, blocks: bool) -> Written {
    let mut payload: Vec<u8> = Vec::new();
    for (name, dims, v) in tensors {
        payload.resize(payload.len().next_multiple_of(32), 0);
        let blocky = blocks && dims.len() >= 2 && dims.iter().take(2).all(|d| d % 32 == 0) && name != crate::nn::ple::PLE_TABLE_TENSOR;
        header = header.tensor(&name, &dims, if blocky { 8 } else { 0 }, payload.len() as u64);
        if !blocky {
            payload.extend(v.into_iter().flat_map(f32::to_le_bytes));
            continue;
        }
        for b in v.chunks_exact(32) {
            let scale = half::f16::from_f32(b.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.0);
            payload.extend_from_slice(&scale.to_bits().to_le_bytes());
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            payload.extend(b.iter().map(|v| (v / scale.to_f32()).round().clamp(-127.0, 127.0) as i8 as u8));
        }
    }
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!("mummu-toy-{}-{}", std::process::id(), N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
    std::fs::create_dir_all(&dir).expect("a directory for the toy");
    let path = dir.join("toy.gguf");
    std::fs::write(&path, header.build_with_payload(&payload)).expect("the toy is written");
    Written(path)
}
