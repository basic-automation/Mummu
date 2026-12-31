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
use crate::spec::{
    BanditArmKind, DomainHint, Drafter, Mode, PromptLookup, SelfDrafter, SpecBandit, SpecCache,
};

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

/// One draft proposal emitted by [`UnifiedDrafter`], tagged with the winning bandit arm.
#[derive(Debug, Clone, PartialEq)]
pub struct DraftProposal {
    pub arm: usize,
    pub kind: BanditArmKind,
    pub tokens: Vec<u32>,
    pub confidence: f64,
}

/// Unified builder wiring native [`MtpDrafter`] heads, universal zero-extra-VRAM
/// [`SelfDrafter`] (via `.mummu` v2 $\mathcal{H}$), and model-free [`PromptLookup`]
/// into one online multi-arm [`SpecBandit`].
pub struct UnifiedDraftBuilder<'a> {
    mtp: Option<MtpDrafter<'a>>,
    self_drafter: Option<SelfDrafter>,
    prompt_lookup: PromptLookup,
    mode: Mode,
    key: Option<String>,
    domain: DomainHint,
}

impl Default for UnifiedDraftBuilder<'_> {
    fn default() -> Self {
        Self::new()
    }
}

impl<'a> UnifiedDraftBuilder<'a> {
    #[must_use]
    pub fn new() -> Self {
        Self {
            mtp: None,
            self_drafter: None,
            prompt_lookup: PromptLookup::default(),
            mode: Mode::Auto,
            key: None,
            domain: DomainHint::General,
        }
    }

    /// Attach a native graph-backed MTP draft head.
    #[must_use]
    pub fn with_mtp(mut self, graph: &'a Graph, embed: Embedding, tag: String) -> Self {
        self.mtp = Some(MtpDrafter::new(graph, embed, tag));
        self
    }

    /// Attach a universal `.mummu` v2 [`SelfDrafter`] (zero extra VRAM).
    #[must_use]
    pub fn with_self_draft(mut self, drafter: SelfDrafter) -> Self {
        self.self_drafter = Some(drafter);
        self
    }

    /// Override the model-free [`PromptLookup`] configuration.
    #[must_use]
    pub fn with_prompt_lookup(mut self, lookup: PromptLookup) -> Self {
        self.prompt_lookup = lookup;
        self
    }

    /// Set the speculation [`Mode`] (default [`Mode::Auto`]).
    #[must_use]
    pub fn with_mode(mut self, mode: Mode) -> Self {
        self.mode = mode;
        self
    }

    /// Set the persistence key for bandit window stats.
    #[must_use]
    pub fn with_key(mut self, key: Option<String>) -> Self {
        self.key = key;
        self
    }

    /// Set the workload [`DomainHint`] (e.g. [`DomainHint::Code`] for LFM2 code-domain thresholds).
    #[must_use]
    pub fn with_domain(mut self, domain: DomainHint) -> Self {
        self.domain = domain;
        self
    }

    /// Construct the [`UnifiedDrafter`] with all configured arms wired into [`SpecBandit`].
    #[must_use]
    pub fn build(self) -> UnifiedDrafter<'a> {
        let mtp_variants = self.mtp.as_ref().map_or(0, Drafter::variants);
        let self_draft_frac = self.self_drafter.as_ref().map(|d| d.subset().active_fraction);
        let bandit = SpecBandit::new(
            self.mode,
            self.key.as_deref(),
            mtp_variants,
            self_draft_frac,
            self.domain,
        );
        UnifiedDrafter {
            mtp: self.mtp,
            self_drafter: self.self_drafter,
            prompt_lookup: self.prompt_lookup,
            bandit,
        }
    }
}

/// Unified speculative drafter racing MTP heads, universal $\mathcal{H}$-guided self-drafting,
/// and n-gram prompt lookup under one [`SpecBandit`] with KV/recurrent rollback.
pub struct UnifiedDrafter<'a> {
    mtp: Option<MtpDrafter<'a>>,
    self_drafter: Option<SelfDrafter>,
    prompt_lookup: PromptLookup,
    bandit: SpecBandit,
}

impl UnifiedDrafter<'_> {
    #[must_use]
    pub fn bandit(&self) -> &SpecBandit {
        &self.bandit
    }

    pub fn bandit_mut(&mut self) -> &mut SpecBandit {
        &mut self.bandit
    }

    /// Extra VRAM used by the self-drafter (always `0` bytes).
    #[must_use]
    pub const fn self_draft_extra_vram_bytes(&self) -> u64 {
        0
    }

    /// Feed newly computed trunk hidden rows to the MTP drafter (if attached).
    pub fn observe_hidden(&mut self, start: usize, hidden: Tensor<2>) {
        if let Some(mtp) = self.mtp.as_mut() {
            mtp.observe(start, hidden);
        }
    }

    /// Refresh MTP trimmed-head readiness, shadow prompt-lookup, pick the winning bandit arm,
    /// and propose gated draft tokens up to `left` (capped by `MAX_WINDOW`, up to 9 verify rows).
    pub fn select_and_propose(
        &mut self,
        history: &[u32],
        left: usize,
        pending_rows: usize,
    ) -> DraftProposal {
        if let Some(mtp) = self.mtp.as_ref() {
            for v in 0..mtp.variants() {
                self.bandit.set_mtp_variant_ready(v, mtp.variant_ready(v));
            }
        }
        // Shadow prompt lookup while plain decoding so it learns acceptance for free.
        let lookup = &mut self.prompt_lookup;
        for arm in self.bandit.arms.iter_mut().filter(|a| a.kind == BanditArmKind::PromptLookup) {
            arm.window.shadow(history, |n| lookup.propose(history, n));
        }

        let arm_idx = self.bandit.select_arm();
        let kind = self.bandit.arms[arm_idx].kind;
        let t = self.bandit.arms[arm_idx].window.next(left);
        if t == 0 {
            return DraftProposal {
                arm: arm_idx,
                kind,
                tokens: Vec::new(),
                confidence: 0.0,
            };
        }

        let started = std::time::Instant::now();
        let auto = self.bandit.mode == Mode::Auto;
        let gated = auto && self.bandit.arms[arm_idx].window.is_on();
        let (mut chain, mut conf) = (1.0f64, 0.0f64);
        let w = &self.bandit.arms[arm_idx].window;
        let mut gate = |i: usize, q: f32| {
            let c = chain * w.calibrated(f64::from(q));
            if gated && !w.worth(pending_rows + i, c, t - i - 1) {
                return false;
            }
            chain = c;
            conf += f64::from(q);
            true
        };

        let tokens = match kind {
            BanditArmKind::Mtp { variant } => {
                if let Some(mtp) = self.mtp.as_mut() {
                    mtp.set_variant(variant);
                    mtp.propose_gated(history, t, &mut gate)
                } else {
                    Vec::new()
                }
            }
            BanditArmKind::SelfDraft { .. } => {
                if let Some(sd) = self.self_drafter.as_mut() {
                    sd.propose_gated(history, t, &mut gate)
                } else {
                    Vec::new()
                }
            }
            BanditArmKind::PromptLookup => self.prompt_lookup.propose_gated(history, t, &mut gate),
        };
        let secs = started.elapsed().as_secs_f64();
        self.bandit.observe_draft(arm_idx, tokens.len(), conf, secs);
        DraftProposal {
            arm: arm_idx,
            kind,
            tokens,
            confidence: conf,
        }
    }

    /// Record a plain single-step decode pass.
    pub fn observe_plain(&mut self, rows: usize, secs: f64) {
        self.bandit.observe_plain(rows, secs);
    }

    /// Record a batched verify pass for `arm`.
    pub fn observe_verify(&mut self, arm: usize, rows: usize, drafted: usize, kept: usize, secs: f64) {
        self.bandit.observe_verify(arm, rows, drafted, kept, secs);
    }

    /// Roll back KV cache or recurrent state snapshot after draft rejection.
    pub fn rollback<C: SpecCache>(&mut self, cache: &mut C, snapshot: Option<C>, committed_len: usize) {
        if let Some(sd) = self.self_drafter.as_mut() {
            sd.rollback_cache(cache, snapshot, committed_len);
        } else {
            SpecBandit::rollback(cache, snapshot, committed_len);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec::{DRAFT_VERIFY_ROWS, SelfDraftConfig, TARGET_VERIFY_3TOK_STEPS};

    fn test_curve(num_experts: usize) -> mummu_format::CurveSection {
        let hierarchy = (0..num_experts)
            .map(|i| mummu_format::CurveMissEntry {
                expert_id: u32::try_from(i).unwrap(),
                worst_miss: (i + 1) as f32 * 0.05,
                unit_count: 8,
                native_bytes: 2048,
                tangent_summary: vec![0.1; 4],
            })
            .collect();
        mummu_format::CurveSection {
            family: mummu_format::CurveFamily::CubicHermite,
            tangent_dim: 4,
            hierarchy,
            adjust_levels: vec![mummu_format::AdjustLevel {
                miss_threshold: 0.0,
                deltas: Vec::new(),
            }],
            coupling_hints: Vec::new(),
        }
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct DummyState {
        len: usize,
        truncatable: bool,
        tag: u32,
    }

    impl SpecCache for DummyState {
        fn can_truncate(&self) -> bool {
            self.truncatable
        }
        fn truncate_to(&mut self, len: usize) {
            self.len = len;
        }
        fn snapshot(&self) -> Self {
            self.clone()
        }
    }

    #[test]
    fn unified_drafter_wires_self_draft_and_prompt_lookup_under_bandit() {
        let curve = test_curve(16);
        let sd = SelfDrafter::new(&curve, None, SelfDraftConfig::default())
            .expect("self drafter")
            .with_proposer(|history, draft_ids, max| {
                assert_eq!(draft_ids.len(), 3, "20% of 16 -> 3 top experts");
                let last = history.last().copied().unwrap_or(0);
                (1..=max).map(|i| (last + u32::try_from(i).unwrap(), 0.92)).collect()
            });

        let mut unified = UnifiedDraftBuilder::new()
            .with_self_draft(sd)
            .with_mode(Mode::Auto)
            .with_domain(DomainHint::Code)
            .build();
        assert_eq!(unified.self_draft_extra_vram_bytes(), 0);
        assert_eq!(unified.bandit().arms.len(), 2);
        assert_eq!(unified.bandit().arms[0].kind, BanditArmKind::SelfDraft { expert_fraction_pct: 19 });
        assert_eq!(unified.bandit().arms[1].kind, BanditArmKind::PromptLookup);

        // Train bandit with fast 3-token verify (1.2x step) and high SelfDraft acceptance.
        for _ in 0..16 {
            unified.observe_plain(1, 0.010);
            unified.observe_verify(0, 3, 2, 2, 0.012);
            unified.observe_verify(0, 9, 8, 7, 0.021);
            unified.observe_verify(1, 3, 2, 0, 0.012);
        }
        assert_eq!(unified.bandit().verify_costs.meets_3tok_target(), Some(true));
        assert!(unified.bandit().verify_costs.verify_3tok_step_ratio().unwrap() <= TARGET_VERIFY_3TOK_STEPS);
        assert_eq!(DRAFT_VERIFY_ROWS[4], 9);

        let proposal = unified.select_and_propose(&[1, 2, 3, 4], 16, 1);
        assert_eq!(proposal.kind, BanditArmKind::SelfDraft { expert_fraction_pct: 19 });
        assert!(!proposal.tokens.is_empty());
        assert_eq!(proposal.tokens[0], 5);

        // Verify rollback works for both KV and recurrent states.
        let mut kv = DummyState { len: 12, truncatable: true, tag: 1 };
        unified.rollback(&mut kv, None, 5);
        assert_eq!(kv.len, 5);

        let mut rec = DummyState { len: 5, truncatable: false, tag: 77 };
        let snap = rec.snapshot();
        rec.len = 12;
        rec.tag = 88;
        unified.rollback(&mut rec, Some(snap), 5);
        assert_eq!(rec, DummyState { len: 5, truncatable: false, tag: 77 });
    }
}
