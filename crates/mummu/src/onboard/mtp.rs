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
//! Draft logits come from a Q4 copy of the head ([`Graph::draft_head`]):
//! a proposal only has to be likely, since the trunk verifies it exactly.
//! Variants 1.. draft over only the most frequent tokens
//! ([`Graph::trim_head`], FR-Spec / VocabTrim), each raced by the driver.
//! Each draft carries its softmax probability, so the driver's early stop
//! ([`Drafter::propose_gated`]) can end a window before drafting on.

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
    /// The model's tag, for its frequency list.
    tag: String,
    /// 0: the full head; `v`: [`crate::spec::TRIM_SIZES`]`[v - 1]`.
    variant: usize,
}

impl<'a> MtpDrafter<'a> {
    #[must_use]
    pub fn new(graph: &'a Graph, embed: Embedding, tag: String) -> Self {
        let d = Self { cache: graph.fresh_cache(), graph, embed, fed: 0, buf: None, tag, variant: 0 };
        // Start the trimmed heads building (in the background).
        if let Some(&n) = Self::sizes(graph).first() {
            let _ = graph.trim_head(n, &d.tag);
        }
        d
    }

    fn sizes(graph: &Graph) -> Vec<usize> {
        let tied = graph.nodes.iter().any(|n| matches!(n.block, super::ir::Block::Head(super::ir::Head::Tied)));
        if tied {
            return Vec::new();
        }
        crate::spec::TRIM_SIZES.iter().copied().filter(|&s| s * 2 <= graph.vocab).collect()
    }

    fn trim(&self) -> Option<(std::sync::Arc<Vec<u32>>, Tensor<2>)> {
        let n = *Self::sizes(self.graph).get(self.variant.checked_sub(1)?)?;
        self.graph.trim_head(n, &self.tag)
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
        let e = crate::nn::kquant::embed(&self.embed, ids);
        let d = h.dims()[1];
        Tensor::cat(vec![crate::backend::move_to(e, &h.device()), h.reshape([1, n, d])], 2)
    }

    /// The argmax of `logits` `[1, n]` (mapped through `ids` for a
    /// trimmed head) and its softmax probability.
    fn argmax(logits: Tensor<2>, ids: Option<&[u32]>) -> (u32, f32) {
        let v = logits.into_data().convert::<f32>().try_to_vec::<f32>().expect("MTP logits read back");
        let (i, max) = v.iter().enumerate().fold((0, f32::NEG_INFINITY), |b, (i, &x)| if x > b.1 { (i, x) } else { b });
        let z: f32 = v.iter().map(|&x| (x - max).exp()).sum();
        let id = ids.map_or_else(|| u32::try_from(i).expect("vocab fits u32"), |ids| ids[i]);
        (id, 1.0 / z.max(1.0))
    }

    /// The draft logits `[1, vocab]` for the last row of `x`, advancing
    /// `cache`: through the graph's Q4 drafting head when it has one
    /// ([`Graph::draft_head`]), else its own head.
    fn draft_logits(graph: &Graph, x: Tensor<3>, past: usize, cache: &mut GraphCache, device: &burn::tensor::Device, trim: Option<&Tensor<2>>) -> Tensor<2> {
        if let Some(wt) = trim {
            let h = graph.head_input(x, past, cache, device);
            let n = h.dims()[0];
            let h = h.narrow(0, n - 1, 1);
            let _s = crate::prof::scope("mtp.trim_head");
            return crate::nn::try_q4s_gemv(&h, wt).unwrap_or_else(|| {
                if matches!(wt.dtype(), burn::tensor::DType::QFloat(_)) { h.matmul(wt.clone().dequantize()) } else { h.matmul(wt.clone()) }
            });
        }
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
        self.propose_gated(history, max, &mut |_, _| true)
    }

    fn variants(&self) -> usize {
        1 + Self::sizes(self.graph).len()
    }

    fn variant_ready(&self, v: usize) -> bool {
        v == 0 || Self::sizes(self.graph).get(v - 1).is_some_and(|&n| self.graph.trim_head(n, &self.tag).is_some())
    }

    fn set_variant(&mut self, v: usize) {
        self.variant = v;
    }

    fn propose_gated(&mut self, history: &[u32], max: usize, keep: &mut dyn FnMut(usize, f32) -> bool) -> Vec<u32> {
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
        // The trunk's device, where its rows are: the token table may be
        // held on the host.
        let device = h.device();
        let trim = self.trim();
        let (ids, wt) = match &trim {
            Some((i, w)) => (Some(i.as_slice()), Some(w)),
            None => (None, None),
        };
        let x = self.features(&history[self.fed + 1..=self.fed + n], h);
        let logits = Self::draft_logits(self.graph, x, self.fed, &mut self.cache, &device, wt);
        self.fed += n;
        let (d, q) = Self::argmax(logits, ids);
        if !keep(0, q) {
            return Vec::new();
        }
        let mut out = vec![d];
        // Further drafts run on a scratch copy of the MTP cache.
        let mut scratch = self.cache.snapshot();
        let mut h = self.last_tap();
        let mut past = self.fed;
        while out.len() < max {
            let x = self.features(&[*out.last().expect("one draft")], h);
            let logits = Self::draft_logits(self.graph, x, past, &mut scratch, &device, wt);
            past += 1;
            let t = scratch.tap.clone().expect("tap");
            let d = t.dims()[2];
            h = t.reshape([1, d]);
            let (tok, q) = Self::argmax(logits, ids);
            if !keep(out.len(), q) {
                break;
            }
            out.push(tok);
        }
        out
    }
}
