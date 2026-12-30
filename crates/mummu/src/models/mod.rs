//! What a language model does ([`CausalLm`]), and the models whose loaders are
//! their own: every language model's is [`crate::onboard`]. All
//! generic over `B: Backend`, all config-driven (hyperparameters come from the
//! checkpoint's `config.json`, never hardcoded).

use burn::tensor::{Device, Tensor};

use crate::decode::{Generated, OnToken, SamplerOptions, argmax_id, top_k_ids};
use crate::spec::SpecCache;

pub mod kokoro;
pub mod whisper;

/// Upper bound on one [`CausalLm::warm_up`] call.
///
/// A warm-up is a fixed, bounded cost paid off the user's critical path —
/// not a place to spend unbounded GPU time — and the measured curve flattens
/// after ~32 steps (`mummu-bench/tests/warmup_f16.rs`), so this ceiling is
/// 8x the useful depth, not a tuning knob.
pub const MAX_WARM_UP_STEPS: usize = 256;

/// The contract every causal LM in the zoo implements.
///
/// A new architecture (Hermes-class function-caller, Gemma, Qwen3, …)
/// provides its cache type, its forward pass, and its EOS check — decoding
/// (greedy, sampled, streamed, cancellable) comes for free from the shared
/// driver.
pub trait CausalLm {
    /// Per-generation decode state (KV cache, conv state, …). Rewindable
    /// ([`SpecCache`]) so the shared driver can speculate over it.
    type Cache: SpecCache + Send + 'static;

    /// A fresh (empty) cache for one generation.
    fn new_cache(&self) -> Self::Cache;

    /// Forward `new_ids` (the whole prompt when `past == 0`, else one decode
    /// token), updating `cache`; returns logits for the **last** position,
    /// `[1, vocab]`.
    fn forward(
        &self,
        new_ids: &[u32],
        past: usize,
        cache: &mut Self::Cache,
        device: &Device,
    ) -> Tensor<2>;

    /// Is `id` an end-of-sequence token for this model?
    fn is_eos(&self, id: u32) -> bool;

    /// Advance the cache over `new_ids` WITHOUT producing logits — the
    /// non-final chunks of a chunked prefill, where a computed head
    /// projection is pure waste (the 27B's host head costs ~68 ms per
    /// chunk). The default runs the full forward and discards it, so a
    /// model earns the saving by overriding (qwen35 skips the final norm
    /// and head); semantics are otherwise identical to [`Self::forward`].
    fn forward_advance(
        &self,
        new_ids: &[u32],
        past: usize,
        cache: &mut Self::Cache,
        device: &Device,
    ) {
        let _ = self.forward(new_ids, past, cache, device);
    }

    /// Prefill `new_ids` with image rows spliced over their placeholder
    /// positions ([`crate::vision::Placed`], absolute positions), logits
    /// for the last position when `need_logits`. `None`: this model takes
    /// no placed rows — the caller keeps the ordinary multimodal path.
    /// Only prefill carries them; decode steps are plain tokens, which is
    /// what lets a picture request take the recorded step after its prompt.
    fn forward_placed(
        &self,
        _new_ids: &[u32],
        _past: usize,
        _cache: &mut Self::Cache,
        _device: &Device,
        _placed: &[crate::vision::Placed],
        _need_logits: bool,
    ) -> Option<Tensor<2>> {
        None
    }

    /// Tokens of a prompt the drivers hand over at once.
    fn prompt_piece(&self) -> usize {
        crate::decode::prefill_chunk_len()
    }

    /// The span a driver may hand over at once for a request that is alone,
    /// wider than [`Self::prompt_piece`]: `None` keeps the piece. A model
    /// earns a wider span by cutting the span into pieces itself (so the
    /// piece keeps its meaning for memory) while walking it in an order
    /// that pays once for the whole span — a split graph reads a prompt a
    /// layer at a time, so experts lent to the card go up once a layer for
    /// the span, not once a piece. The span is bounded by what the card
    /// has room for beside the weights; a saved point where prompts part
    /// still cuts it, and a stopped request still ends at the next node
    /// ([`crate::init::checkpoint`]).
    fn lone_prompt_span(&self, _device: &Device) -> Option<usize> {
        None
    }

    /// [`Self::forward`] with logits for **every** position of `new_ids`:
    /// `[new_ids.len(), vocab]`, row `i` predicting the token after
    /// `new_ids[i]`. What speculative decoding verifies a draft window with
    /// in one pass. A model earns it by building its head input with
    /// [`logit_rows`]; one that does not returns its usual `[1, vocab]`,
    /// which the driver detects (and then stops speculating).
    fn forward_rows(
        &self,
        new_ids: &[u32],
        past: usize,
        cache: &mut Self::Cache,
        device: &Device,
    ) -> Tensor<2> {
        let _rows = AllRows::enter();
        self.forward(new_ids, past, cache, device)
    }

    /// [`Self::forward_rows`] stopped at the head's input: `[new_ids.len(),
    /// hidden]`, the caches advanced exactly as `forward_rows` advances
    /// them. With [`Self::head_logits`] it lets the verify pass run the
    /// output layer only on the rows it still needs (the lazy head,
    /// [`crate::spec::tune_lazy_head`]). `None` for a model that does not
    /// split its head off (the default); nothing then has run.
    fn forward_rows_hidden(&self, _new_ids: &[u32], _past: usize, _cache: &mut Self::Cache, _device: &Device) -> Option<Tensor<2>> {
        None
    }

    /// The output layer over head-input rows from
    /// [`Self::forward_rows_hidden`]: `[rows, vocab]` logits.
    fn head_logits(&self, _hidden: Tensor<2>) -> Option<Tensor<2>> {
        None
    }

    /// A short tag telling this model's weights apart from other models of
    /// the same type and vocabulary, for the speculation tunes persisted
    /// per model × machine ([`crate::decode::spec_key`]). Empty by default
    /// (the type name and vocabulary then stand for the model).
    fn spec_tag(&self) -> String {
        String::new()
    }

    /// The trunk hidden rows the last forward produced, `[rows, d]` (every
    /// row of that forward, before any head span) — what a multi-token-
    /// prediction drafter reads. `None` for a model without MTP layers.
    fn last_hidden(&self, _cache: &Self::Cache) -> Option<Tensor<2>> {
        None
    }

    /// A drafter over the checkpoint's own multi-token-prediction layers
    /// ([`crate::onboard::mtp::MtpDrafter`]), when it has any. The shared
    /// decode driver feeds it [`Self::last_hidden`] after every forward.
    fn mtp_drafter(&self) -> Option<Box<dyn crate::spec::Drafter + Send + '_>> {
        None
    }

    /// A forward found no room on the card: free what can go (kept states,
    /// then experts home) so the step can run again beside the weights.
    /// Whether anything went. The ordinary decode drivers call this and
    /// read the chat again, as the recorded step does (#239); a model with
    /// nothing to free keeps the default.
    fn make_room_after_failure(&self) -> bool {
        false
    }

    /// Full decode: prefill once, then one token per step, stopping at EOS,
    /// `max_tokens`, or a `Break` from `on_token` (streaming + cooperative
    /// cancellation). Greedy (`temperature == 0`) keeps the argmax on-device.
    fn generate(
        &self,
        prompt_ids: &[u32],
        max_tokens: usize,
        opts: &SamplerOptions,
        device: &Device,
        on_token: impl FnMut(u32) -> std::ops::ControlFlow<()>,
    ) -> impl std::future::Future<Output = Result<Vec<u32>, String>> {
        async move {
            crate::decode::speculative_loop(
                self,
                prompt_ids,
                max_tokens,
                opts,
                device,
                on_token,
                crate::spec::Mode::Auto,
            )
            .await
            .map(|g| g.ids)
        }
    }

    /// Greedy decode (the parity-gate path): [`Self::generate`] at
    /// temperature 0 with no streaming.
    fn greedy_generate(
        &self,
        prompt_ids: &[u32],
        max_tokens: usize,
        device: &Device,
    ) -> impl std::future::Future<Output = Result<Vec<u32>, String>> {
        // The options must outlive the future, so own them here rather than
        // passing a temporary that dies at the end of this statement.
        async move {
            let opts = SamplerOptions::greedy();
            self.generate(prompt_ids, max_tokens, &opts, device, |_| {
                std::ops::ControlFlow::Continue(())
            })
            .await
        }
    }

    /// Parity probe: top-k next-token ids for a single prefill.
    fn first_token(
        &self,
        prompt_ids: &[u32],
        k: usize,
        device: &Device,
    ) -> impl std::future::Future<Output = Result<Vec<u32>, String>> {
        assert!(!prompt_ids.is_empty(), "first_token: empty prompt");
        assert!(k >= 1, "first_token: k must be >= 1");
        async move {
            let mut cache = self.new_cache();
            let logits = self.forward(prompt_ids, 0, &mut cache, device);
            let v = logits
                .into_data_async()
                .await
                .map_err(|e| format!("logits readback: {e:?}"))?
                .convert::<f32>()
                .try_to_vec::<f32>()
                .map_err(|e| format!("logits readback: {e:?}"))?;
            Ok(top_k_ids(&v, k))
        }
    }

    /// Post-import **sanity smoke**: one forward on `probe_ids` must yield
    /// finite, correctly-sized (`expected_vocab`-wide), non-degenerate logits.
    /// The liveness gate an app calls right after `install` to catch a
    /// silently-broken import — corrupt weights (NaN), a config/tokenizer vocab
    /// mismatch, or a dead/zero-init forward — none of which a checked *load*
    /// can see. This is not parity (an arbitrary import has no reference); it
    /// proves the model actually computes. See [`crate::import::logit_sanity`].
    fn sanity_check(
        &self,
        probe_ids: &[u32],
        expected_vocab: usize,
        device: &Device,
    ) -> impl std::future::Future<Output = Result<crate::import::SanitySmoke, String>> {
        assert!(!probe_ids.is_empty(), "sanity_check: empty probe prompt");
        assert!(
            expected_vocab > 0,
            "sanity_check: expected_vocab must be positive"
        );
        async move {
            let mut cache = self.new_cache();
            let logits = self.forward(probe_ids, 0, &mut cache, device);
            let v = logits
                .into_data_async()
                .await
                .map_err(|e| format!("logits readback: {e:?}"))?
                .convert::<f32>()
                .try_to_vec::<f32>()
                .map_err(|e| format!("logits readback: {e:?}"))?;
            crate::import::logit_sanity(&v, expected_vocab).map_err(|e| e.to_string())
        }
    }

    /// Pay the **cold-start tax off the user's critical path**: one prefill
    /// plus `steps` greedy decode steps on a throwaway cache, discarded.
    ///
    /// A freshly-started process decodes its first tokens far slower than its
    /// steady state — measured on Qwen2.5-1.5B at f16, the first 32 tokens run
    /// at 12.5 tok/s against a steady 37.6, and the curve is *flat* from token
    /// 33 on (`mummu-bench/tests/warmup_f16.rs`). `CubeCL` already persists its
    /// **autotune** choices to disk across processes, so what is left is
    /// per-process kernel compilation and pipeline creation, which the wgpu
    /// runtime does not cache anywhere (`CompilationCache` is wired for CUDA
    /// and HIP only in cubecl 0.10) — no configuration can carry it, only
    /// spending it earlier can. A consumer that opens short agent turns should
    /// call this once after `install`/load, beside
    /// [`Self::sanity_check`].
    ///
    /// Warms the **decode** step, whose kernels are shape-stable (`t == 1`).
    /// Prefill kernels are keyed by prompt length, so a caller who cares about
    /// TTFT should pass a `probe_ids` of its own typical prompt length rather
    /// than a token or two.
    ///
    /// Returns the number of forwards executed (`steps + 1`). Every step reads
    /// its argmax back, exactly as real decoding does — an unsynchronized
    /// warm-up would queue work and return before the GPU had run any of it.
    fn warm_up(
        &self,
        probe_ids: &[u32],
        steps: usize,
        device: &Device,
    ) -> impl std::future::Future<Output = Result<usize, String>> {
        // Validate EAGERLY, outside the future: an argument bound that only
        // fires when the future is awaited is a contract the caller can hold
        // wrong indefinitely (and a `should_panic` test never sees).
        assert!(!probe_ids.is_empty(), "warm_up: empty probe prompt");
        assert!(steps >= 1, "warm_up: steps must be >= 1");
        assert!(
            steps <= MAX_WARM_UP_STEPS,
            "warm_up: {steps} steps exceeds the {MAX_WARM_UP_STEPS} bound"
        );
        async move {
            let mut cache = self.new_cache();
            let logits = self.forward(probe_ids, 0, &mut cache, device);
            let mut next = argmax_id(logits).await?;
            let mut forwards = 1usize;
            for past in (probe_ids.len()..).take(steps) {
                let logits = self.forward(&[next], past, &mut cache, device);
                next = argmax_id(logits).await?;
                forwards += 1;
            }

            debug_assert_eq!(
                forwards,
                steps + 1,
                "warm_up must run exactly one prefill plus `steps` decode forwards"
            );
            Ok(forwards)
        }
    }
}

thread_local! {
    static ALL_ROWS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// While alive, [`logit_rows`] on this thread keeps every position (see
/// [`CausalLm::forward_rows`]). A forward is synchronous, so the scope never
/// crosses an await.
pub(crate) struct AllRows(bool);

impl AllRows {
    pub(crate) fn enter() -> Self {
        Self::carry(true)
    }

    /// Set this thread's scope to `on`: how a forward that moves to a pool
    /// worker takes the caller's [`Self::active`] with it.
    pub(crate) fn carry(on: bool) -> Self {
        Self(ALL_ROWS.with(|c| c.replace(on)))
    }

    /// Is this thread inside [`CausalLm::forward_rows`]?
    pub(crate) fn active() -> bool {
        ALL_ROWS.with(std::cell::Cell::get)
    }
}

impl Drop for AllRows {
    fn drop(&mut self) {
        let prev = self.0;
        ALL_ROWS.with(|c| c.set(prev));
    }
}

thread_local! {
    static BEST_ONLY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// While alive, whoever runs a forward on this thread reads of its logits
/// only which is the largest, so the output layer may say the others roughly
/// ([`crate::nn::kquant::coarse`]). Entered by what knows the request's
/// settings; without it every logit is the weights'. A scope of one thread
/// over one synchronous forward, as [`AllRows`] is.
pub(crate) struct BestOnly(bool);

impl BestOnly {
    /// Set this thread's scope to `on`, also to what [`Self::active`] was on
    /// the thread a forward came from.
    pub(crate) fn carry(on: bool) -> Self {
        Self(BEST_ONLY.with(|c| c.replace(on)))
    }

    /// Does the caller read the largest logit alone?
    pub(crate) fn active() -> bool {
        BEST_ONLY.with(std::cell::Cell::get)
    }
}

impl Drop for BestOnly {
    fn drop(&mut self) {
        let prev = self.0;
        BEST_ONLY.with(|c| c.set(prev));
    }
}

/// `(start, len)` of the positions of a `t`-token forward whose logits are
/// wanted: `(t - 1, 1)` normally, `(0, t)` inside
/// [`CausalLm::forward_rows`]. [`logit_rows`] for heads that are not a
/// plain reshape.
#[must_use]
pub fn logit_span(t: usize) -> (usize, usize) {
    if ALL_ROWS.with(std::cell::Cell::get) { (0, t) } else { (t - 1, 1) }
}

/// The head's input from the final hidden states `x` (`[1, t, hidden]`):
/// the last position (`[1, hidden]`) for an ordinary forward, every
/// position (`[t, hidden]`) inside [`CausalLm::forward_rows`]. Every model
/// builds its head input through this, which is what lets the shared
/// speculative driver verify a window on any of them.
#[must_use]
pub fn logit_rows<const D: usize>(x: Tensor<D>, hidden: usize) -> Tensor<2> {
    let t = x.dims()[1];
    if ALL_ROWS.with(std::cell::Cell::get) {
        x.reshape([t, hidden])
    } else {
        x.narrow(1, t - 1, 1).reshape([1, hidden])
    }
}

/// [`CausalLm::generate`] with an output grammar, saying why it stopped.
///
/// A free function rather than a trait method on purpose: the returned
/// future must stay `Send` for mummu-serve to spawn it, and a trait method
/// returning `impl Future` does not reliably leak that. `constraint` vetoes
/// any token that would break the grammar and decides when the value is
/// complete (see [`crate::constrain`]). `on_token` may also be abandoned
/// mid-prompt (see [`OnToken`]).
///
/// # Errors
///
/// A logits readback that fails (the device returned an error or a
/// non-float buffer), or a constraint that vetoes every token so no
/// candidate can be sampled — both from [`crate::decode::generate_loop`].
pub async fn generate_constrained<M>(
    model: &M,
    prompt_ids: &[u32],
    max_tokens: usize,
    opts: &SamplerOptions,
    device: &Device,
    on_token: impl OnToken,
    constraint: Option<&mut dyn crate::constrain::Constraint>,
) -> Result<Generated, String>
where
    M: CausalLm + Sync,
{
    generate_reusing(model, None, prompt_ids, max_tokens, opts, device, on_token, constraint).await
}

/// [`generate_constrained`] resuming its prefill from, and keeping its
/// state in, a prompt-reuse store ([`crate::reuse`]) when one is given.
///
/// # Errors
/// As [`generate_constrained`].
#[allow(clippy::too_many_arguments)]
pub async fn generate_reusing<M>(
    model: &M,
    reuse: Option<&crate::reuse::Store>,
    prompt_ids: &[u32],
    max_tokens: usize,
    opts: &SamplerOptions,
    device: &Device,
    on_token: impl OnToken,
    constraint: Option<&mut dyn crate::constrain::Constraint>,
) -> Result<Generated, String>
where
    // `Sync`, not `Send`: the future holds `&M` across every await, and
    // `&M: Send` is exactly `M: Sync`. Stating it here is what makes the
    // `Send` guarantee above checkable instead of hoped for — every model in
    // the zoo already satisfies it, so this closes a hole rather than
    // narrowing what can be decoded.
    M: CausalLm + Sync,
{
    // Unconstrained decoding speculates (exact: see `decode::speculative_loop`);
    // a grammar vetoes per token, so it keeps the one-token loop.
    let Some(constraint) = constraint else {
        return crate::decode::speculative_loop_reusing(
            model,
            prompt_ids,
            max_tokens,
            opts,
            device,
            on_token,
            crate::spec::Mode::Auto,
            Some(usize::MAX),
            reuse,
        )
        .await;
    };
    let constraint = Some(constraint);
    let resumed = reuse.and_then(|r| r.resume_for(model, prompt_ids, device));
    let start = resumed.as_ref().map_or(0, |r| r.at);
    let mut cache = resumed.map_or_else(|| model.new_cache(), |r| r.cache);
    let len = prompt_ids.len();
    let mut recorder = reuse.map(|r| r.recorder(len, crate::decode::prefill_chunk_len(), &cache));
    let piece = crate::reuse::prompt_piece(model, recorder.as_ref());
    // Every token fed so far, so a step that finds no room can read the
    // chat again from it ([`crate::decode::secured`]).
    let mut fed: Vec<u32> = prompt_ids[..start].to_vec();
    let out = crate::decode::generate_loop_from(
        |ids, past, need_logits| {
            let rebuild = fed.clone();
            let out = crate::decode::secured(model, device, &mut cache, &rebuild, |cache| {
                let (ids, past) = crate::reuse::first_piece(model, recorder.as_mut(), ids, past, len, cache, device);
                let out = if need_logits {
                    Some(model.forward(ids, past, cache, device))
                } else {
                    model.forward_advance(ids, past, cache, device);
                    None
                };
                if let Some(r) = recorder.as_mut()
                    && past < len
                {
                    r.at(past + ids.len(), len, cache);
                }
                out
            });
            fed.extend_from_slice(ids);
            out
        },
        prompt_ids,
        start,
        piece,
        max_tokens,
        opts,
        |id| model.is_eos(id),
        on_token,
        constraint,
    )
    .await;
    if let (Some(store), Some(r)) = (reuse, recorder) {
        store.keep(prompt_ids, r.points());
    }
    out
}

/// What [`generate_multimodal`] decodes over: the prompt, the image rows
/// already placed in it, and how to sample.
///
/// Bundled rather than passed loose so the call stays readable; every field
/// is exactly the argument it replaces, and the two that are borrowed for
/// the whole decode (the token callback and the constraint) stay separate
/// parameters.
pub struct MultimodalPrompt<'a> {
    /// The tokenized prompt, placeholder runs included.
    pub ids: &'a [u32],
    /// The tower's output and the prompt positions it belongs at; see
    /// [`crate::vision::place`].
    pub placed: &'a [crate::vision::Placed],
    /// Decode ceiling, as in [`generate_constrained`].
    pub max_tokens: usize,
    /// Temperature, top-k and seed.
    pub opts: &'a SamplerOptions,
    /// The device the trunk runs on.
    pub device: &'a Device,
}

/// [`generate_constrained`] for a prompt that carries images.
///
/// For a model whose vision tower projects into its hidden space. Text-only
/// callers should use [`generate_constrained`], which is the same decode
/// loop without the splice.
///
/// `prompt.placed` carries the tower's output and the prompt positions it
/// belongs at; see [`crate::vision::place`]. The splice happens per prefill
/// chunk, so an image spanning a chunk boundary is handled in pieces.
///
/// # Errors
///
/// As [`generate_constrained`]: a failed logits readback, or a constraint
/// that leaves no admissible token.
pub async fn generate_multimodal(
    model: &crate::onboard::Graph,
    prompt: &MultimodalPrompt<'_>,
    on_token: impl OnToken,
    constraint: Option<&mut dyn crate::constrain::Constraint>,
) -> Result<Generated, String> {
    // An image has no token to look its rows for every layer up by.
    if model.nodes.iter().any(|n| matches!(n.block, crate::onboard::ir::Block::LayerRows(_))) {
        return Err("images in a model with rows of its own for every layer are not implemented".into());
    }
    let mut cache = model.new_cache();
    crate::decode::generate_loop_from(
        |ids, past, need_logits| {
            let x = crate::vision::splice(crate::disk::token_rows(model, ids, prompt.device), past, prompt.placed);
            model.forward_embeds(x, past, &mut cache, prompt.device, need_logits)
        },
        prompt.ids,
        0,
        model.prompt_piece(),
        prompt.max_tokens,
        prompt.opts,
        |id| model.is_eos(id),
        on_token,
        constraint,
    )
    .await
}
