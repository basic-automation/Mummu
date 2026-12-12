//! The graph-backed multi-token-prediction drafter: any model whose loader
//! builds an MTP graph (features `[embed(tok) | h]` → [`super::ir::Block::MtpInput`]
//! → block(s) → [`super::ir::Block::Tap`] → head) drafts through it.
//!
//! The MTP block has its own attention cache over the committed sequence:
//! row `p` of it is fed `(h_p, tok_{p+1})` — the trunk's hidden state at
//! `p` and the token that followed. The decode driver hands the trunk's
//! hidden rows over after every forward ([`crate::spec::Drafter::observe`]);
//! a proposal first feeds every row whose next token is now committed, the
//! last of which yields draft 1, then drafts on with the MTP block's own
//! residual as the next `h`, on a snapshot that is thrown away afterwards.
//!
//! Draft logits come from a Q8 copy of the head ([`Graph::draft_head`]):
//! a proposal only has to be likely, since the trunk verifies it exactly.

use burn::nn::Embedding;
use burn::tensor::{Int, Tensor, TensorData};

use super::{Graph, GraphCache};
use crate::spec::{Drafter, SpecCache};

/// See the module docs.
pub struct MtpDrafter<'a> {
    graph: &'a Graph,
    embed: Embedding,
    cache: GraphCache,
    /// Rows fed into `cache` (positions `0..fed`).
    fed: usize,
    /// Observed trunk rows for positions `fed..fed + n`, not fed yet.
    buf: Option<Tensor<2>>,
}

impl<'a> MtpDrafter<'a> {
    #[must_use]
    pub fn new(graph: &'a Graph, embed: Embedding) -> Self {
        Self { cache: graph.fresh_cache(), graph, embed, fed: 0, buf: None }
    }

    fn buffered(&self) -> usize {
        self.buf.as_ref().map_or(0, |b| b.dims()[0])
    }

    /// `[1, n, E + d]` features: the embeddings of `tokens` beside `h`.
    fn features(&self, tokens: &[u32], h: Tensor<2>) -> Tensor<3> {
        let device = self.embed.weight.val().device();
        let ids: Vec<i32> = tokens.iter().map(|&t| i32::try_from(t).expect("token id fits i32")).collect();
        let n = ids.len();
        let ids = Tensor::<1, Int>::from_data(TensorData::new(ids, [n]), (&device, crate::backend::int_dtype(&device))).reshape([1, n]);
        let e = self.embed.forward(ids);
        let d = h.dims()[1];
        Tensor::cat(vec![e, h.to_device(&device).reshape([1, n, d])], 2)
    }

    fn argmax(logits: Tensor<2>) -> u32 {
        let v = logits.into_data().convert::<f32>().try_to_vec::<f32>().expect("MTP logits read back");
        let (i, _) = v.iter().enumerate().fold((0, f32::NEG_INFINITY), |b, (i, &x)| if x > b.1 { (i, x) } else { b });
        u32::try_from(i).expect("vocab fits u32")
    }

    /// The draft logits `[1, vocab]` for the last row of `x`, advancing
    /// `cache`: through the graph's Q8 drafting head when it has one
    /// ([`Graph::draft_head`]), else its own head.
    fn draft_logits(graph: &Graph, x: Tensor<3>, past: usize, cache: &mut GraphCache, device: &burn::tensor::Device) -> Tensor<2> {
        let Some(wq) = graph.draft_head() else {
            return graph.forward_embeds(x, past, cache, device, true).expect("logits asked");
        };
        let h = graph.head_input(x, past, cache, device);
        let n = h.dims()[0];
        let h = h.narrow(0, n - 1, 1);
        let _s = crate::prof::scope("mtp.draft_head");
        crate::nn::try_q4s_gemv(&h, &wq).unwrap_or_else(|| h.matmul(wq.dequantize()))
    }

    /// The tap's last row `[1, d]`.
    fn last_tap(&self) -> Tensor<2> {
        let t = self.cache.tap.clone().expect("the MTP graph taps its residual");
        let [_, n, d] = t.dims();
        t.narrow(1, n - 1, 1).reshape([1, d])
    }
}

impl Drafter for MtpDrafter<'_> {
    fn observe(&mut self, start: usize, hidden: Tensor<2>) {
        let n = hidden.dims()[0];
        if start + n <= self.fed {
            return;
        }
        // Rows before `fed` are already in the MTP cache.
        let skip = self.fed.saturating_sub(start);
        let hidden = hidden.narrow(0, skip, n - skip);
        let at = start + skip - self.fed;
        let have = self.buffered();
        if at > have {
            // A gap (a forward the driver did not report): drop the buffer.
            self.buf = None;
            return;
        }
        self.buf = Some(match self.buf.take() {
            Some(b) if at > 0 => Tensor::cat(vec![b.narrow(0, 0, at), hidden], 0),
            _ => hidden,
        });
    }

    fn propose(&mut self, history: &[u32], max: usize) -> Vec<u32> {
        if max == 0 || history.len() < 2 {
            return Vec::new();
        }
        // Rewind past a rejected stretch the driver re-fed.
        if self.fed >= history.len() {
            self.cache.truncate_to(history.len() - 1);
            self.fed = history.len() - 1;
        }
        // Row p pairs with history[p + 1].
        let n = self.buffered().min(history.len() - 1 - self.fed);
        if n == 0 || self.fed + n != history.len() - 1 {
            // The newest token's trunk row is not here yet: nothing to draft from.
            return Vec::new();
        }
        let buf = self.buf.take().expect("n > 0");
        let rest = buf.dims()[0] - n;
        let h = buf.clone().narrow(0, 0, n);
        self.buf = (rest > 0).then(|| buf.narrow(0, n, rest));
        let device = self.embed.weight.val().device();
        let x = self.features(&history[self.fed + 1..=self.fed + n], h);
        let logits = Self::draft_logits(self.graph, x, self.fed, &mut self.cache, &device);
        self.fed += n;
        let mut out = vec![Self::argmax(logits)];
        // Further drafts run on a scratch copy of the MTP cache.
        let mut scratch = self.cache.snapshot();
        let mut h = self.last_tap();
        let mut past = self.fed;
        while out.len() < max {
            let x = self.features(&[*out.last().expect("one draft")], h);
            let logits = Self::draft_logits(self.graph, x, past, &mut scratch, &device);
            past += 1;
            let t = scratch.tap.clone().expect("tap");
            let d = t.dims()[2];
            h = t.reshape([1, d]);
            out.push(Self::argmax(logits));
        }
        out
    }
}
