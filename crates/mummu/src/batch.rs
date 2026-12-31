//! Continuous batching over the captured decode step.
//!
//! A [`Batcher`] holds one static state ([`crate::capture::StaticDecode`])
//! with room for several sequences, and steps every live one in a single
//! dispatch. Sequences come and go between steps: [`Batcher::admit`]
//! prefills a prompt on the ordinary path and seeds it into the next free
//! slot, [`Batcher::step`] advances them all and reports each one's token,
//! and a sequence that stops (EOS, its token budget, a closed constraint)
//! leaves its slot — the last live sequence moves into it, so the live ones
//! always occupy the first slots and a step runs only those (rounded up to a
//! power of two: one graph per tier, not per count).
//!
//! The graphs outlive any one call: the batcher keeps every graph it
//! captured, per (slot tier, length bucket), for as long as the buffers they
//! recorded exist — across requests, which is the point (a capture costs
//! several runs of the step). What can invalidate them is the caller's to
//! say: [`Batcher::set_epoch`] drops them all when the model's weights moved,
//! and [`Batcher::release`] drops everything.
//!
//! # The model
//!
//! A graph's closure is run again only while it is being captured, or on a
//! backend without hardware graphs, where a replay re-runs it. Either way
//! that happens inside a batcher call, which borrows the model; the closures
//! reach it through a cell that holds the pointer for exactly that call and
//! is empty otherwise, so a graph kept between requests holds no reference
//! to a model that may since have moved. One thread, as for
//! [`crate::capture`]: every call on a batcher from the thread that made it.

use std::collections::HashMap;
use std::sync::atomic::{AtomicPtr, Ordering};
use std::sync::{Arc, Mutex};

use burn::tensor::{Device, Int, Tensor};

use crate::capture::{
    StaticDecode, StaticState, Step, StepMode, capture_rewound, index, initial_ctx, lock, write_all,
};
use crate::constrain::Constraint;
pub use crate::decode::Finish;
use crate::decode::{Cancel, Picker, SamplerOptions, prefill_chunk_len};
use crate::nn::MAX_CONTEXT_TOKENS;
use crate::onboard::place::{TRIES, attempt, short_of_memory};
use crate::nn::static_kv::bucket;

/// The model a batcher call is running on, for the graphs' closures: set for
/// the duration of the call (see the module docs), empty otherwise.
struct ModelCell<M> {
    ptr: AtomicPtr<M>,
}

impl<M> ModelCell<M> {
    const fn new() -> Self {
        Self {
            ptr: AtomicPtr::new(std::ptr::null_mut()),
        }
    }

    /// The model of the call in progress.
    ///
    /// # Panics
    ///
    /// Outside a batcher call — a graph's closure run with no model attached.
    fn get(&self) -> &M {
        let p = self.ptr.load(Ordering::Acquire);
        assert!(!p.is_null(), "a batched step ran with no model attached");
        // SAFETY: the pointer is only non-null between `Attached::new` and
        // its drop, which bracket a batcher call holding `&M` for longer
        // than any use made here (the closures run synchronously inside
        // that call). `M: Sync` makes the shared access sound.
        unsafe { &*p }
    }
}

/// Holds `m` in the cell until dropped (a panic included).
struct Attached<'a, M>(&'a ModelCell<M>);

impl<'a, M> Attached<'a, M> {
    fn new(cell: &'a ModelCell<M>, m: &M) -> Self {
        cell.ptr
            .store(std::ptr::from_ref(m).cast_mut(), Ordering::Release);
        Self(cell)
    }
}

impl<M> Drop for Attached<'_, M> {
    fn drop(&mut self) {
        self.0.ptr.store(std::ptr::null_mut(), Ordering::Release);
    }
}

/// A sequence's handle, stable while it lives (its slot is not).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SeqId(u64);

/// What a sequence did on a step (or on admission).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Event {
    /// It emitted this token.
    Token(u32),
    /// It stopped, and has left the batch.
    Done(Finish),
}

/// One sequence to admit.
pub struct Admission<'a> {
    pub prompt_ids: &'a [u32],
    pub max_tokens: usize,
    pub opts: &'a SamplerOptions,
    /// Decides which ids may be emitted, and when the value is complete
    /// (see [`crate::constrain`]).
    pub constraint: Option<Box<dyn Constraint>>,
    /// The request that brought it went away: the prefill stops at the next
    /// node of its walk, and the admission ends [`Finish::Cancelled`] (see
    /// [`Batcher::admit`]). The prefill runs on the thread that steps the
    /// batch, so every stretch spent on a prompt nobody waits for is a
    /// stretch every live sequence waits through.
    pub cancel: Option<&'a Cancel>,
    /// States kept between requests: the prompt's prefill resumes from the
    /// longest prefix one covers, and leaves its own behind.
    pub reuse: Option<&'a crate::reuse::Store>,
}

struct Seq {
    id: SeqId,
    /// Optional chat/conversation owner for multi-chat continuous batching.
    chat_id: Option<u64>,
    picker: Picker,
    constraint: Option<Box<dyn Constraint>>,
    /// The token the next step feeds, at position `pos`.
    next: u32,
    pos: usize,
    /// The tokens before it, `pos` of them: what its state is made from
    /// again when a step found no memory.
    fed: Vec<u32>,
    /// Positions it can reach: its prompt plus its `max_tokens`.
    limit: usize,
    emitted: usize,
    max_tokens: usize,
}

/// The step's two inputs for one slot tier, rewritten in place.
struct Inputs {
    tokens: Arc<Mutex<Tensor<2, Int>>>,
    positions: Arc<Mutex<Tensor<1, Int>>>,
}

/// The longest prompt + generation `model` takes on the static path.
#[must_use]
pub fn context<M: StaticDecode>(model: &M) -> usize {
    model
        .trained_context()
        .unwrap_or(MAX_CONTEXT_TOKENS)
        .min(MAX_CONTEXT_TOKENS)
}

/// Whether a request of `prompt_len` tokens and `max_tokens` fits
/// [`context`].
#[must_use]
pub fn fits<M: StaticDecode>(model: &M, prompt_len: usize, max_tokens: usize) -> bool {
    prompt_len.saturating_add(max_tokens) <= context(model)
}

/// Tokens of an admission's prompt handed over at once: a lone request
/// takes the whole prompt where the model allows a span that wide
/// (`span`, [`crate::models::CausalLm::lone_prompt_span`]), never narrower
/// than its piece; beside live sequences, and without such a span, the
/// piece. A saved point where prompts part cuts whatever this returns.
fn prefill_span(alone: bool, span: Option<usize>, piece: usize, prompt_len: usize) -> usize {
    match (alone, span) {
        (true, Some(span)) => span.max(piece).min(prompt_len.max(1)),
        _ => piece,
    }
}

/// See the module docs.
pub struct Batcher<M: StaticDecode> {
    device: Device,
    mode: StepMode,
    max_slots: usize,
    /// The longest context the model takes (positions).
    ceiling: usize,
    cell: Arc<ModelCell<M>>,
    epoch: u64,
    /// [`StaticDecode::recording_stamp`] of the graphs.
    stamp: u64,
    state: Option<Arc<Mutex<M::State>>>,
    inputs: HashMap<usize, Inputs>,
    /// Per (slot tier, length bucket) — at most one per tier, for tier 1 and
    /// the tier in use (see [`Batcher::forward`]).
    graphs: HashMap<(usize, usize), burn::tensor::Graph<Tensor<2>, Step<'static>>>,
    /// The most card memory a captured graph has held per slot of its tier:
    /// what a wider tier's graph is charged before it exists (see
    /// [`Batcher::charge`]). 0 until the first capture.
    graph_per_slot: u64,
    /// Live sequences; index = slot.
    seqs: Vec<Seq>,
    next_id: u64,
    /// The card had no room for recordings: these sequences step op by op.
    plain: bool,
    /// Slots whose sequences stopped on the step being picked: scratch,
    /// cleared and refilled every step rather than allocated afresh.
    finished: Vec<usize>,
}

impl<M: StaticDecode + Sync + 'static> Batcher<M> {
    /// A batcher for up to `max_slots` sequences of `model` on `device`, or
    /// `None` when the model cannot take the static path there or `mode` is
    /// [`StepMode::Dynamic`]. A model whose step cannot be captured there (a
    /// split model, see [`StaticDecode::static_capturable`]) steps op by op
    /// whatever `mode` asks.
    #[must_use]
    pub fn new(model: &M, device: &Device, max_slots: usize, mode: StepMode) -> Option<Self> {
        if mode == StepMode::Dynamic || !model.static_supported(device) {
            return None;
        }
        let mode = if model.static_capturable(device) {
            mode
        } else {
            StepMode::Static
        };
        let ceiling = context(model);
        Some(Self {
            device: device.clone(),
            mode,
            max_slots: max_slots.max(1),
            ceiling,
            cell: Arc::new(ModelCell::new()),
            epoch: 0,
            stamp: model.recording_stamp(),
            state: None,
            inputs: HashMap::new(),
            graphs: HashMap::new(),
            graph_per_slot: 0,
            seqs: Vec::new(),
            next_id: 0,
            plain: false,
            finished: Vec::new(),
        })
    }

    /// Live sequences.
    #[must_use]
    pub const fn active(&self) -> usize {
        self.seqs.len()
    }

    /// Recorded-step capture backend auto-selected for this batcher's device.
    #[must_use]
    pub fn capture_backend(&self) -> crate::capture::CaptureBackend {
        crate::capture::CaptureBackend::for_device(&self.device)
    }

    /// Whether `model` is split across host and accelerator for this batcher's
    /// device (supported on the static path, stepped op-by-op rather than
    /// captured as one monolithic GPU graph).
    #[must_use]
    pub fn is_split_model(&self, model: &M) -> bool {
        model.static_supported(&self.device) && !model.static_capturable(&self.device)
    }

    /// Active bucketed KV capacity for the currently live sequences, or `0`
    /// when the batch is empty.
    #[must_use]
    pub fn kv_bucket(&self) -> usize {
        if self.seqs.is_empty() {
            return 0;
        }
        let furthest = self.seqs.iter().map(|s| s.pos).max().unwrap_or(0);
        let max_ctx = self
            .state
            .as_ref()
            .map_or(self.ceiling, |s| lock(s).shape().1);
        bucket(furthest, max_ctx)
    }

    /// Bucketed KV capacity required for a sequence of `prompt_len` prompt
    /// tokens generating up to `max_tokens` tokens, clamped to this batcher's
    /// context ceiling.
    #[must_use]
    pub fn kv_bucket_for(&self, prompt_len: usize, max_tokens: usize) -> usize {
        let total = prompt_len.saturating_add(max_tokens).min(self.ceiling);
        if total == 0 {
            return 0;
        }
        bucket(total.saturating_sub(1), self.ceiling)
    }

    /// Power-of-two slot tier currently in use for the live sequences, or `0`
    /// when the batch is empty.
    #[must_use]
    pub fn slot_tier(&self) -> usize {
        let live = self.seqs.len();
        if live == 0 {
            return 0;
        }
        let slots = self
            .state
            .as_ref()
            .map_or(self.max_slots, |s| lock(s).shape().0);
        self.tier_for(live, slots)
    }

    /// Number of distinct live chat sessions in the batch (each anonymous
    /// sequence without a `chat_id` counts as its own session).
    #[must_use]
    pub fn active_chats(&self) -> usize {
        let mut seen = std::collections::HashSet::new();
        let mut anonymous = 0usize;
        for seq in &self.seqs {
            if let Some(chat_id) = seq.chat_id {
                seen.insert(chat_id);
            } else {
                anonymous += 1;
            }
        }
        seen.len() + anonymous
    }

    /// Admit a sequence associated with `chat_id` for multi-chat continuous
    /// batching (supported on both monolithic and split models).
    ///
    /// # Errors
    ///
    /// As [`Self::admit`].
    ///
    /// # Panics
    ///
    /// As [`Self::admit`].
    pub fn admit_for_chat(
        &mut self,
        model: &M,
        chat_id: u64,
        adm: Admission<'_>,
    ) -> Result<(SeqId, Vec<Event>), String> {
        let (seq_id, events) = self.admit(model, adm)?;
        if let Some(seq) = self.seqs.iter_mut().find(|s| s.id == seq_id) {
            seq.chat_id = Some(chat_id);
        }
        Ok((seq_id, events))
    }

    /// Cancel every live sequence belonging to `chat_id`, retiring their slots
    /// cleanly and returning how many sequences were cancelled.
    pub fn cancel_chat(&mut self, chat_id: u64) -> usize {
        let slots: Vec<usize> = self
            .seqs
            .iter()
            .enumerate()
            .filter_map(|(slot, s)| (s.chat_id == Some(chat_id)).then_some(slot))
            .collect();
        let count = slots.len();
        for slot in slots.into_iter().rev() {
            self.retire(slot);
        }
        count
    }

    /// Whether another sequence can be admitted.
    #[must_use]
    pub const fn has_room(&self) -> bool {
        self.seqs.len() < self.max_slots
    }

    /// Whether a request of `prompt_len + max_tokens` positions fits the
    /// model's context (else decode it on the ordinary path).
    #[must_use]
    pub const fn fits(&self, prompt_len: usize, max_tokens: usize) -> bool {
        prompt_len.saturating_add(max_tokens) <= self.ceiling
    }

    /// The model's weights are at `epoch` (the caller counts every move):
    /// graphs recorded against other weights are dropped.
    pub fn set_epoch(&mut self, epoch: u64) {
        if epoch != self.epoch {
            self.drop_graphs();
            self.epoch = epoch;
        }
    }

    /// Drop every graph, the state and the sequences in it, and hand the
    /// memory back to the device.
    pub fn release(&mut self) {
        self.seqs.clear();
        self.finished.clear();
        self.graphs.clear();
        self.inputs.clear();
        self.state = None;
        crate::backend::return_memory(&self.device);
    }

    fn drop_graphs(&mut self) {
        if !self.graphs.is_empty() {
            self.graphs.clear();
            crate::backend::return_memory(&self.device);
        }
    }

    /// Stop sequence `id` now (its request went away). Unknown ids are
    /// ignored.
    pub fn cancel(&mut self, id: SeqId) {
        if let Some(slot) = self.seqs.iter().position(|s| s.id == id) {
            self.retire(slot);
        }
    }

    /// Admit a sequence: prefill its prompt on the ordinary path, seed it
    /// into the next slot and pick its first token. The events are that
    /// token and/or why it stopped at once (it is then not in the batch) —
    /// [`Finish::Cancelled`] alone when its [`Admission::cancel`] was raised
    /// before the prefill finished, which then stops at the next node of its walk.
    ///
    /// # Errors
    ///
    /// A failed readback, a constraint with no legal token, a full batch or
    /// a request past the model's context.
    ///
    /// # Panics
    ///
    /// When the prompt is empty, `max_tokens` is 0, or the options are
    /// invalid (see [`crate::decode::sample_id_filtered`]).
    pub fn admit(&mut self, model: &M, adm: Admission<'_>) -> Result<(SeqId, Vec<Event>), String> {
        let Admission {
            prompt_ids,
            max_tokens,
            opts,
            mut constraint,
            cancel,
            reuse,
        } = adm;
        assert!(!prompt_ids.is_empty(), "admit: empty prompt");
        assert!(max_tokens >= 1, "admit: max_tokens must be >= 1");
        if !self.has_room() {
            return Err("the batch is full".to_owned());
        }
        if !self.fits(prompt_ids.len(), max_tokens) {
            return Err("the request is longer than the model's context".to_owned());
        }
        let abandoned = || cancel.is_some_and(Cancel::is_cancelled);
        if abandoned() {
            return Ok(self.cancelled());
        }
        let cell = Arc::clone(&self.cell);
        let _attached = Attached::new(&cell, model);
        let prompt_len = prompt_ids.len();
        let slot = self.seqs.len();
        if slot == 0 && std::mem::take(&mut self.plain) {
            self.state = None;
        }
        self.secured(model, |b| {
            b.make_room(model, slot + 1, prompt_len);
            Ok(())
        })?;
        // The prompt, on the ordinary path, in the same chunks as
        // `generate_loop`'s prefill.
        // A hit still to be judged runs the prompt three times over: not
        // while other sequences wait on this one.
        let resumed = reuse
            .filter(|r| self.seqs.is_empty() || r.verdict() == crate::reuse::Verdict::Accepted)
            .and_then(|r| r.resume_for(model, prompt_ids, &self.device));
        let mut done = resumed.as_ref().map_or(0, |r| r.at);
        let mut cache = resumed.map_or_else(|| model.new_cache(), |r| r.cache);
        let mut recorder = reuse.map(|r| r.recorder(prompt_len, prefill_chunk_len(), &cache));
        // Alone, the whole prompt at once where the model takes a span that
        // wide ([`crate::models::CausalLm::lone_prompt_span`]: a split graph walks it a
        // layer at a time in its own pieces, so lent experts go up once a
        // layer, not once a piece), else in the widest pieces it takes —
        // alone or joining others: admission is charged for that piece
        // beside the live state (`place::prompt_bytes`), and the prefill
        // runs whole on this thread either way, so narrower pieces would
        // only add forwards. A saved point where prompts part still cuts
        // the span (`Recorder::stop`).
        let alone = self.seqs.is_empty();
        let piece = crate::reuse::prompt_piece(model, recorder.as_ref());
        let chunk = prefill_span(alone, alone.then(|| model.lone_prompt_span(&self.device)).flatten(), piece, prompt_len);
        let mut logits = None;
        let mut prefill = || {
            while done < prompt_len {
                if abandoned() {
                    return false;
                }
                let end = done.saturating_add(chunk).min(prompt_len);
                let end = recorder.as_ref().map_or(end, |r| r.stop(done, end));
                if end == prompt_len {
                    logits = Some(model.forward(&prompt_ids[done..end], done, &mut cache, &self.device));
                } else {
                    model.forward_advance(&prompt_ids[done..end], done, &mut cache, &self.device);
                }
                done = end;
                if let Some(r) = recorder.as_mut() {
                    r.at(done, prompt_len, &cache);
                }
            }
            true
        };
        // A stopped request ends at the next node of the walk, not at the
        // end of the span it was handed: the cancel rides the checkpoint
        // every node already asks.
        let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match cancel {
            Some(c) => crate::init::stoppable(Some(c.stop_flag()), &mut prefill),
            None => prefill(),
        }));
        match ran {
            Ok(true) => {}
            Ok(false) => return Ok(self.cancelled()),
            Err(p) if p.is::<crate::init::Cancelled>() && abandoned() => return Ok(self.cancelled()),
            Err(p) => std::panic::resume_unwind(p),
        }
        if let (Some(store), Some(r)) = (reuse, recorder) {
            store.keep(prompt_ids, r.points());
        }
        let logits = logits.expect("a non-empty prompt");
        self.secured(model, |b| {
            b.make_room(model, slot + 1, prompt_len);
            let state = Arc::clone(b.state.as_ref().expect("make_room built the state"));
            model.seed_static(&mut lock(&state), slot, &cache);
            #[cfg(test)]
            tests::may_fail(&b.device);
            Ok(())
        })?;
        drop(cache);
        let mut picker = Picker::new(opts);
        picker.seed_history(prompt_ids);
        let id = pollster::block_on(picker.pick(
            logits,
            None,
            constraint.as_deref(),
            prompt_len,
            |t| model.is_eos(t),
        ))?;
        let seq_id = SeqId(self.next_id);
        self.next_id += 1;
        let (token, stop) = settle(
            model,
            id,
            &mut constraint,
            1,
            max_tokens,
            prompt_len,
            self.ceiling,
        );
        let events: Vec<Event> = token
            .map(Event::Token)
            .into_iter()
            .chain(stop.map(Event::Done))
            .collect();
        if stop.is_none() {
            picker.note(id);
            self.seqs.push(Seq {
                id: seq_id,
                chat_id: None,
                picker,
                constraint,
                next: id,
                pos: prompt_len,
                fed: prompt_ids.to_vec(),
                limit: prompt_len.saturating_add(max_tokens),
                emitted: 1,
                max_tokens,
            });
        }
        Ok((seq_id, events))
    }

    /// An admission abandoned before its prefill finished: an id that never
    /// entered the batch, and why.
    fn cancelled(&mut self) -> (SeqId, Vec<Event>) {
        let id = SeqId(self.next_id);
        self.next_id += 1;
        (id, vec![Event::Done(Finish::Cancelled)])
    }

    /// One step for every live sequence: each one's events (a token, a
    /// stop, or a token and then a stop), in slot order. Sequences that stop
    /// leave the batch.
    ///
    /// # Errors
    ///
    /// A failed readback, an id outside the vocabulary (NaN logits), or a
    /// constraint with no legal token — the batch is then in an unknown
    /// state and should be released.
    pub fn step(&mut self, model: &M) -> Result<Vec<(SeqId, Event)>, String> {
        let mut events = Vec::new();
        self.step_into(model, &mut events)?;
        Ok(events)
    }

    /// [`Self::step`], reporting into `events` (cleared first) so a caller
    /// stepping every token reuses the one short list instead of allocating
    /// it afresh each step. On an error `events` holds whatever was picked
    /// before it and is not to be read.
    ///
    /// # Errors
    ///
    /// As [`Self::step`].
    pub fn step_into(&mut self, model: &M, events: &mut Vec<(SeqId, Event)>) -> Result<(), String> {
        events.clear();
        if self.seqs.is_empty() {
            return Ok(());
        }
        let cell = Arc::clone(&self.cell);
        let _attached = Attached::new(&cell, model);
        let (logits, argmax) = self.secured(model, |b| {
            let logits = b.forward(model);
            #[cfg(test)]
            tests::may_fail(&b.device);
            let argmax = b.argmax(&logits)?;
            Ok((logits, argmax))
        })?;
        self.pick_all(model, &logits, argmax.as_deref(), events)?;
        // Highest slot first, so each retirement leaves the lower ones put.
        let mut finished = std::mem::take(&mut self.finished);
        for slot in finished.drain(..).rev() {
            self.retire(slot);
        }
        self.finished = finished;
        Ok(())
    }

    /// Run `f` and wait for its work. When the card has no memory for it,
    /// everything the batch holds there goes, experts go home, the live
    /// sequences are read again and `f` runs once more, up to [`TRIES`] times
    /// in all. The device is asked before anything is picked from what it
    /// says: a failed allocation reports nothing by itself.
    ///
    /// # Errors
    /// What `f` ends in, or the device's error.
    fn secured<R>(&mut self, model: &M, mut f: impl FnMut(&mut Self) -> Result<R, String>) -> Result<R, String> {
        let device = self.device.clone();
        let mut left = TRIES;
        loop {
            left -= 1;
            let ran = attempt(&device, || {
                if left + 1 < TRIES {
                    self.plain |= left == 0;
                    self.rebuild(model);
                }
                f(self)
            });
            let e = match ran {
                Ok(Ok(r)) => return Ok(r),
                Ok(Err(e)) | Err(e) => e,
            };
            if left == 0 || !short_of_memory(&e) {
                return Err(e);
            }
            self.graphs.clear();
            self.inputs.clear();
            self.state = None;
            let sent = StaticDecode::make_room_after_failure(model);
            crate::backend::return_memory(&device);
            crate::capture::say_again(self.seqs.len(), sent, &e);
        }
    }

    /// A new state, every live sequence in it as it was before its next token.
    fn rebuild(&mut self, model: &M) {
        let furthest = self.seqs.iter().map(|s| s.pos).max().unwrap_or(0);
        self.make_room(model, self.seqs.len().max(1), furthest);
        let state = Arc::clone(self.state.as_ref().expect("make_room built the state"));
        if self.plain {
            model.stop_recording(&mut lock(&state));
        }
        for (slot, seq) in self.seqs.iter().enumerate() {
            let (mut cache, mut at) = (model.new_cache(), 0);
            for part in seq.fed.chunks(model.prompt_piece()) {
                model.forward_advance(part, at, &mut cache, &self.device);
                at += part.len();
            }
            model.seed_static(&mut lock(&state), slot, &cache);
        }
    }

    /// The step itself over the live sequences' tier: inputs rewritten in
    /// place, then the tier's graph for this bucket replayed (captured the
    /// first time) — or run op by op in [`StepMode::Static`]. `[tier, vocab]`
    /// logits; rows past the live sequences are idle slots.
    fn forward(&mut self, model: &M) -> Tensor<2> {
        let live = self.seqs.len();
        let furthest = self.seqs.iter().map(|s| s.pos).max().unwrap_or(0);
        self.make_room(model, live, furthest);
        let state = Arc::clone(self.state.as_ref().expect("make_room built the state"));
        let (slots, max_ctx) = lock(&state).shape();
        let tier = self.tier_for(live, slots);
        let int = crate::backend::int_dtype(&self.device);
        let inputs = self.inputs.entry(tier).or_insert_with(|| Inputs {
            tokens: Arc::new(Mutex::new(Tensor::<2, Int>::zeros(
                [tier, 1],
                (&self.device, int),
            ))),
            positions: Arc::new(Mutex::new(Tensor::<1, Int>::zeros(
                [tier],
                (&self.device, int),
            ))),
        });
        let (tokens, positions) = (Arc::clone(&inputs.tokens), Arc::clone(&inputs.positions));
        // Idle slots of the tier run at position 0 on token 0: their own rows
        // only, overwritten by the next sequence seeded there.
        let fill = |f: fn(&Seq) -> usize| -> Vec<i32> {
            (0..tier)
                .map(|i| self.seqs.get(i).map_or(0, |s| index(f(s))))
                .collect()
        };
        write_all(&tokens, fill(|s| s.next as usize), [tier, 1], &self.device);
        write_all(&positions, fill(|s| s.pos), [tier], &self.device);
        let _ = Device::sync(&self.device);
        let len = bucket(furthest, max_ctx);
        let stamp = model.recording_stamp();
        if std::mem::replace(&mut self.stamp, stamp) != stamp {
            self.drop_graphs();
        }
        // A long prompt may have sent routed experts home since: their step
        // reads back, which nothing can record, and a graph recorded before
        // reads weights that are gone.
        let captured = self.mode == StepMode::Captured && !self.plain && {
            let still = model.static_capturable(&self.device);
            if !still {
                self.drop_graphs();
            }
            still
        };
        if !captured {
            // The same values on the host: the step's per-slot nodes read
            // them there, not back from the card.
            let host: Vec<(u32, usize)> = (0..tier).map(|i| self.seqs.get(i).map_or((0, 0), |s| (s.next, s.pos))).collect();
            return model.forward_static(&lock(&tokens), &lock(&positions), &host, &mut lock(&state), len);
        }
        // Graphs held: one per tier, for tier 1 — a request alone, the common
        // case — and one wider tier, the last one used. Every graph keeps its
        // whole working set on the card (on the 2B ~210 MiB per slot of its
        // tier), so keeping each tier's and each bucket's was the batch's
        // largest cost: 3.2 GB of graphs for one 8-slot burst, which ran the
        // card out of memory. A new graph replaces its tier's other bucket,
        // and a wider tier replaces the wider tier held.
        if !self.graphs.contains_key(&(tier, len)) {
            let before = self.graphs.len();
            self.graphs
                .retain(|&(t, _), _| t != tier && (tier == 1 || t == 1));
            if self.graphs.len() != before {
                crate::backend::return_memory(&self.device);
            }
        }
        let graph = self.graphs.entry((tier, len)).or_insert_with(|| {
            let (cell, st, tk, ps) = (
                Arc::clone(&self.cell),
                Arc::clone(&state),
                Arc::clone(&tokens),
                Arc::clone(&positions),
            );
            let record: Step<'static> = Box::new(move || {
                // No host copy inside a recording (see
                // `StaticDecode::forward_static`).
                cell.get().forward_static(&lock(&tk), &lock(&ps), &[], &mut lock(&st), len)
            });
            let started = std::time::Instant::now();
            let reserved = || self.device.memory_pool_usage().map_or(0, |u| u.bytes_reserved);
            let before = reserved();
            let graph = capture_rewound(&state, &self.device, record);
            let held = reserved().saturating_sub(before);
            self.graph_per_slot = self.graph_per_slot.max(held / tier as u64);
            eprintln!(
                "[mummu] batched decode step captured for {tier} slot(s), a {len}-key bucket, in {:.0} ms ({} MiB held)",
                started.elapsed().as_secs_f64() * 1e3,
                held >> 20
            );
            graph
        });
        // SAFETY: every buffer the graph touched — the state, this tier's
        // inputs, the model's weights — is alive: the state and inputs are
        // only replaced after `drop_graphs`, and weights that moved were
        // announced through `set_epoch`, which dropped the graphs. One
        // thread, and the inputs were synced above.
        unsafe { graph.replay() }.clone()
    }

    /// The slot tier a step over `live` sequences runs: the smallest power of
    /// two holding them — or, with more than one live, a wider tier whose
    /// graph is held. A batch shrinking as its sequences finish keeps its
    /// graph rather than recapturing at every halving: on the 2B an 8-slot
    /// step costs a few milliseconds more than a 2-slot one, and a capture
    /// 0.5-0.9 s of every sequence's time.
    fn tier_for(&self, live: usize, slots: usize) -> usize {
        let needed = live.next_power_of_two().min(slots);
        if needed == 1 {
            return 1;
        }
        self.graphs
            .keys()
            .map(|&(t, _)| t)
            .filter(|&t| t >= needed && t <= slots)
            .min()
            .unwrap_or(needed)
    }

    /// One readback for every greedy row's argmax.
    fn argmax(&self, logits: &Tensor<2>) -> Result<Option<Vec<i64>>, String> {
        if !self.seqs.iter().any(|s| s.picker.consults() == 1) {
            return Ok(None);
        }
        let read = logits.clone().argmax(1).into_data().convert::<i64>().try_to_vec::<i64>();
        read.map(Some).map_err(|e| format!("argmax readback: {e:?}"))
    }

    /// Each live sequence's pick from its row of `logits`, applied: the
    /// events into `events` (cleared by the caller), the slots that stopped
    /// into the batcher's scratch.
    fn pick_all(&mut self, model: &M, logits: &Tensor<2>, argmax: Option<&[i64]>, events: &mut Vec<(SeqId, Event)>) -> Result<(), String> {
        let vocab = logits.dims()[1];
        self.finished.clear();
        // The scratch is taken out so the picks can borrow the sequences
        // while it fills; it goes back before any return past this point.
        let mut finished = std::mem::take(&mut self.finished);
        let picked = self.pick_rows(model, logits, argmax, vocab, events, &mut finished);
        self.finished = finished;
        picked
    }

    fn pick_rows(&mut self, model: &M, logits: &Tensor<2>, argmax: Option<&[i64]>, vocab: usize, events: &mut Vec<(SeqId, Event)>, finished: &mut Vec<usize>) -> Result<(), String> {
        for (slot, seq) in self.seqs.iter_mut().enumerate() {
            let hint = argmax
                .and_then(|a| u32::try_from(a[slot]).ok())
                .filter(|_| seq.picker.consults() == 1);
            let row = logits.clone().narrow(0, slot, 1);
            let past = seq.pos + 1;
            let id = pollster::block_on(seq.picker.pick(
                row,
                hint,
                seq.constraint.as_deref(),
                past,
                |t| model.is_eos(t),
            ))?;
            if id as usize >= vocab {
                return Err(format!(
                    "decode step {past}: id {id} is outside the {vocab}-token vocab — NaN logits / numeric collapse on this backend?"
                ));
            }
            let (token, stop) = settle(
                model,
                id,
                &mut seq.constraint,
                seq.emitted + 1,
                seq.max_tokens,
                past,
                self.ceiling,
            );
            if let Some(t) = token {
                seq.picker.note(t);
                seq.fed.push(seq.next);
                seq.next = t;
                seq.pos = past;
                seq.emitted += 1;
                events.push((seq.id, Event::Token(t)));
            }
            if let Some(why) = stop {
                finished.push(slot);
                events.push((seq.id, Event::Done(why)));
            }
        }
        Ok(())
    }

    /// Ensure a state with at least `slots` slots and room past position
    /// `pos`, keeping what it holds. New buffers drop the graphs.
    fn make_room(&mut self, model: &M, slots: usize, pos: usize) {
        let want = self.shape_for(slots, pos);
        let Some(state) = &self.state else {
            self.state = Some(Arc::new(Mutex::new(model.static_state(
                want.0,
                want.1,
                &self.device,
            ))));
            return;
        };
        if want != lock(state).shape() {
            let state = Arc::clone(state);
            self.drop_graphs();
            lock(&state).resize(want.0, want.1);
        }
    }

    /// The state shape that holds `slots` sequences and position `pos`,
    /// grown from the current one the way [`Self::make_room`] grows it —
    /// doubling, so what [`Self::bytes_with`] charges is what it allocates.
    fn shape_for(&self, slots: usize, pos: usize) -> (usize, usize) {
        let Some(state) = &self.state else {
            let want = slots.next_power_of_two().min(self.max_slots).max(slots);
            return (want, initial_ctx(pos + 1, self.ceiling));
        };
        let (have, mut max_ctx) = lock(state).shape();
        let mut want = have;
        while want < slots {
            want = (want * 2).min(self.max_slots).max(slots);
        }
        while pos >= max_ctx && max_ctx < self.ceiling {
            max_ctx = max_ctx.saturating_mul(2).min(self.ceiling);
        }
        (want, max_ctx)
    }

    /// Bytes the batch's state holds now on its device.
    #[must_use]
    pub fn bytes(&self, model: &M) -> u64 {
        self.bytes_on(model, &self.device)
    }

    fn bytes_on(&self, model: &M, device: &Device) -> u64 {
        self.state.as_ref().map_or(0, |s| {
            let (slots, ctx) = lock(s).shape();
            model.static_bytes(slots, ctx, device)
        })
    }

    /// What admitting a request of `prompt` tokens and `max_tokens` adds to
    /// the card at most: its state at full length, the live sequences' grown
    /// to theirs, and — when the batch would then need a wider slot tier
    /// than it has a graph for — that tier's graph, priced per slot from the
    /// graphs captured so far. `None` while that price is unknown (nothing
    /// captured yet); a caller then waits a step.
    #[must_use]
    pub fn charge(&self, model: &M, prompt: usize, max_tokens: usize) -> Option<u64> {
        let state = self
            .bytes_with(model, Some((prompt, max_tokens)))
            .saturating_sub(self.bytes(model));
        if self.mode != StepMode::Captured {
            return Some(state);
        }
        let tier = (self.seqs.len() + 1)
            .next_power_of_two()
            .min(self.max_slots);
        if self.graphs.keys().any(|&(t, _)| t >= tier) {
            return Some(state);
        }
        if self.graph_per_slot == 0 {
            return None;
        }
        Some(state.saturating_add(self.graph_per_slot.saturating_mul(tier as u64)))
    }

    /// [`Self::charge`]'s twin for the host: what admitting the request
    /// adds at most to the state of the model's layers on the host — a split
    /// model keeps their KV and recurrent state in host memory. Nothing for
    /// a model wholly on the batch's device (and a model on the host has
    /// all of it in [`Self::charge`]).
    #[must_use]
    pub fn charge_host(&self, model: &M, prompt: usize, max_tokens: usize) -> u64 {
        let host = crate::backend::cpu_device();
        if host == self.device {
            return 0;
        }
        self.bytes_with_on(model, Some((prompt, max_tokens)), &host)
            .saturating_sub(self.bytes_on(model, &host))
    }

    /// Bytes the batch's state grows to at most — every live sequence run to
    /// its last position, and, when `extra` is a request's prompt length and
    /// `max_tokens`, that one admitted too. What a caller that plans the
    /// card's memory charges a batch before it admits one more.
    #[must_use]
    pub fn bytes_with(&self, model: &M, extra: Option<(usize, usize)>) -> u64 {
        self.bytes_with_on(model, extra, &self.device)
    }

    fn bytes_with_on(&self, model: &M, extra: Option<(usize, usize)>, device: &Device) -> u64 {
        let slots = self.seqs.len() + usize::from(extra.is_some());
        if slots == 0 {
            return self.bytes_on(model, device);
        }
        let last = self
            .seqs
            .iter()
            .map(|s| s.limit)
            .chain(extra.map(|(prompt, max)| prompt.saturating_add(max)))
            .max()
            .unwrap_or(1)
            .min(self.ceiling)
            .saturating_sub(1);
        let (s, ctx) = self.shape_for(slots, last);
        model.static_bytes(s, ctx, device)
    }

    /// Remove the sequence in `slot`; the last live one moves into it.
    fn retire(&mut self, slot: usize) {
        let last = self.seqs.len() - 1;
        if slot != last
            && let Some(state) = &self.state
        {
            lock(state).move_slot(last, slot);
        }
        self.seqs.swap_remove(slot);
    }
}

/// What a picked `id` means for its sequence: whether it is emitted, and
/// whether the sequence stops — `generate_loop`'s rules, in its order. EOS
/// stops without emitting; otherwise the token is emitted (the constraint
/// accepts it) and the sequence stops if its value closed, it has emitted
/// its `max_tokens` (`emitted` counts this one), or position `next_pos`,
/// where this token would be fed, is past the model's context.
fn settle<M: StaticDecode>(
    model: &M,
    id: u32,
    constraint: &mut Option<Box<dyn Constraint>>,
    emitted: usize,
    max_tokens: usize,
    next_pos: usize,
    ceiling: usize,
) -> (Option<u32>, Option<Finish>) {
    if model.is_eos(id) {
        return (None, Some(Finish::Eos));
    }
    if let Some(c) = constraint.as_deref_mut() {
        c.accept(id);
    }
    let stop = if constraint.as_deref().is_some_and(Constraint::is_complete) {
        Some(Finish::Complete)
    } else if emitted >= max_tokens {
        Some(Finish::Length)
    } else if next_pos >= ceiling {
        Some(Finish::Context)
    } else {
        None
    };
    (Some(id), stop)
}

/// One sequence for [`run`]: admitted before step `at`, with its options,
/// cancelled before step `cancel_at` when set.
#[cfg(test)]
pub(crate) struct Planned<'a> {
    pub at: usize,
    pub prompt: &'a [u32],
    pub max_tokens: usize,
    pub opts: SamplerOptions,
    pub cancel_at: Option<usize>,
}

/// Drive a batcher through `plan` until every sequence stops: each one's
/// emitted tokens, in plan order.
#[cfg(test)]
pub(crate) fn run<M: StaticDecode + Sync + 'static>(
    model: &M,
    device: &Device,
    max_slots: usize,
    mode: StepMode,
    plan: &[Planned<'_>],
) -> Vec<Vec<u32>> {
    let mut batch = Batcher::new(model, device, max_slots, mode).expect("static path");
    let mut out = vec![Vec::new(); plan.len()];
    let mut ids: Vec<Option<SeqId>> = vec![None; plan.len()];
    let record = |out: &mut Vec<Vec<u32>>, ids: &[Option<SeqId>], id: SeqId, e: Event| {
        if let (Some(i), Event::Token(t)) = (ids.iter().position(|&s| s == Some(id)), e) {
            out[i].push(t);
        }
    };
    let mut step = 0;
    loop {
        for (i, p) in plan.iter().enumerate() {
            if p.at == step {
                let (id, events) = batch
                    .admit(
                        model,
                        Admission {
                            prompt_ids: p.prompt,
                            max_tokens: p.max_tokens,
                            opts: &p.opts,
                            constraint: None,
                            cancel: None,
                            reuse: None,
                        },
                    )
                    .expect("admits");
                ids[i] = Some(id);
                for e in events {
                    record(&mut out, &ids, id, e);
                }
            }
            if p.cancel_at == Some(step)
                && let Some(id) = ids[i]
            {
                batch.cancel(id);
            }
        }
        let pending = plan.iter().any(|p| p.at > step);
        if batch.active() == 0 && !pending {
            break;
        }
        for (id, e) in batch.step(model).expect("steps") {
            record(&mut out, &ids, id, e);
        }
        step += 1;
    }
    batch.release();
    out
}

#[cfg(test)]
mod tests {
    use std::ops::ControlFlow;

    use super::*;
    use crate::capture::greedy_decode;
    use crate::models::CausalLm;

    thread_local! {
        /// Which of the coming calls of [`may_fail`] find no memory.
        static FAILS: std::cell::RefCell<std::collections::VecDeque<bool>> = const { std::cell::RefCell::new(std::collections::VecDeque::new()) };
    }

    /// The end of a setup or a step: when its turn has come, an allocation no
    /// device has room for, as the device reports it.
    pub(super) fn may_fail(device: &Device) {
        if !FAILS.with_borrow_mut(|f| f.pop_front().unwrap_or(false)) {
            return;
        }
        assert!(!crate::backend::is_flex(device), "failed to reserve 64 bytes of device memory: out of device memory allocating 64 bytes");
        let sum = Tensor::<1>::zeros([1usize << 40], device).add_scalar(1.0).sum();
        eprintln!("the sum of what does not fit: {:?}", sum.into_data());
    }

    fn a_failed_allocation_costs_no_token_on(device: &Device, toys: Vec<crate::onboard::toys::Toy>, modes: &[StepMode]) {
        let opts = SamplerOptions::greedy();
        let mut ran = 0;
        for toy in toys {
            let m = toy.graph(device);
            m.static_on.store(true, Ordering::Relaxed);
            for &mode in modes {
                if Batcher::new(&m, device, 2, mode).is_none() {
                    continue;
                }
                let go = |fails: &[usize]| {
                    FAILS.set((0..64).map(|i| fails.contains(&i)).collect());
                    let mut b = Batcher::new(&m, device, 2, mode).expect("static path");
                    let mut out = std::collections::HashMap::<SeqId, Vec<u32>>::new();
                    let mut note = |events: Vec<(SeqId, Event)>| {
                        for (id, e) in events {
                            if let Event::Token(t) = e {
                                out.entry(id).or_default().push(t);
                            }
                        }
                    };
                    for prompt in [&[3u32, 14, 15, 9, 26][..], &[7, 1]] {
                        let adm = Admission { prompt_ids: prompt, max_tokens: 6, opts: &opts, constraint: None, cancel: None, reuse: None };
                        let (id, e) = b.admit(&m, adm).expect("admits");
                        note(e.into_iter().map(|e| (id, e)).collect());
                        note(b.step(&m).expect("steps"));
                    }
                    while b.active() > 0 {
                        note(b.step(&m).expect("steps"));
                    }
                    b.release();
                    let mut out: Vec<_> = out.into_iter().collect();
                    out.sort_by_key(|(id, _)| id.0);
                    out
                };
                let whole = go(&[]);
                // Setting up the first, a step, setting up the second beside
                // it, and a step three times over.
                for fails in [&[0][..], &[1], &[2], &[4, 5, 6], &[0, 2, 4, 6]] {
                    assert_eq!(go(fails), whole, "{} {mode:?}, failing at {fails:?}", toy.name);
                }
                // One failure too many is an error, and the next batch works.
                FAILS.set(vec![true; TRIES].into());
                let mut b = Batcher::new(&m, device, 2, mode).expect("static path");
                let adm = || Admission { prompt_ids: &[3, 14], max_tokens: 2, opts: &opts, constraint: None, cancel: None, reuse: None };
                let e = b.admit(&m, adm()).expect_err("no room however often");
                assert!(short_of_memory(&e), "{e}");
                b.release();
                assert_eq!(go(&[]), whole, "{} after an error", toy.name);
                ran += 1;
            }
        }
        assert!(ran > 1, "{ran} cases ran");
    }

    /// A decode step, or setting one up, that finds no memory runs again from
    /// the tokens it had, and every sequence says what it would have said.
    #[test]
    fn a_failed_allocation_costs_no_token() {
        a_failed_allocation_costs_no_token_on(&crate::backend::cpu_device(), crate::onboard::toys::Toy::all(), &[StepMode::Static]);
    }

    /// The same with the card's own failure, recorded steps included.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_a_failed_allocation_costs_no_token() {
        use crate::onboard::toys::Toy;
        a_failed_allocation_costs_no_token_on(&crate::backend::cuda_device(), vec![Toy::plain(), Toy::delta(), Toy::mixture()], &[StepMode::Static, StepMode::Captured]);
    }

    /// A lone request's whole prompt goes over at once where the model
    /// allows the span; beside live sequences, or without the span, the
    /// piece stands, and a span never narrows it.
    #[test]
    fn a_lone_prompt_goes_over_whole_where_the_model_allows() {
        assert_eq!(prefill_span(true, Some(8192), 1024, 4096), 4096, "the whole prompt");
        assert_eq!(prefill_span(true, Some(2048), 1024, 4096), 2048, "the span the card has room for");
        assert_eq!(prefill_span(true, Some(512), 1024, 4096), 1024, "never narrower than the piece");
        assert_eq!(prefill_span(true, None, 1024, 4096), 1024, "no span, the piece");
        assert_eq!(prefill_span(false, Some(8192), 1024, 4096), 1024, "beside live sequences, the piece");
    }

    /// A bug is not taken for a full card, and a device that failed for good
    /// is not asked again.
    #[test]
    fn only_missing_memory_is_tried_again() {
        assert!(short_of_memory("failed to reserve 8 bytes of device memory: out of device memory allocating 8 bytes"));
        assert!(short_of_memory("The server is in an invalid state"));
        assert!(!short_of_memory("index out of bounds"));
        assert!(!short_of_memory("out of device memory, then CUDA_ERROR_ILLEGAL_ADDRESS"));
    }

    fn planned(at: usize, prompt: &[u32], max_tokens: usize) -> Planned<'_> {
        Planned {
            at,
            prompt,
            max_tokens,
            opts: SamplerOptions::greedy(),
            cancel_at: None,
        }
    }

    /// Sequences that arrive while others are decoding, and stop at
    /// different lengths (so slots move under the ones still running),
    /// decode exactly what they decode alone — in both static modes.
    #[test]
    fn late_arrivals_decode_as_they_would_alone() {
        let device = crate::backend::cpu_device();
        let model = crate::onboard::toys::served(&device);
        let prompts: [&[u32]; 4] = [
            &[3, 14, 15],
            &[9, 26, 5, 35, 8],
            &[1],
            &[7, 7, 2, 40, 41, 42, 43],
        ];
        let plan = [
            planned(0, prompts[0], 14),
            planned(2, prompts[1], 4),
            planned(3, prompts[2], 9),
            planned(5, prompts[3], 6),
        ];
        for mode in [StepMode::Static, StepMode::Captured] {
            let got = run(&model, &device, 4, mode, &plan);
            for (p, g) in plan.iter().zip(&got) {
                let alone =
                    greedy_decode(&model, p.prompt, p.max_tokens, &device, StepMode::Dynamic);
                assert_eq!(g, &alone, "{mode:?}: prompt {:?}", p.prompt);
            }
        }
    }

    /// A sequence cancelled mid-decode leaves the batch; the ones around it
    /// (one of them moved into its slot) carry on unchanged, and a slot
    /// count of 2 forces a third sequence to wait for the first to leave.
    #[test]
    fn a_cancelled_sequence_leaves_the_others_unchanged() {
        let device = crate::backend::cpu_device();
        let model = crate::onboard::toys::served(&device);
        let prompts: [&[u32]; 3] = [&[3, 14, 15], &[9, 26, 5], &[11, 12]];
        let mut plan = [
            planned(0, prompts[0], 10),
            planned(0, prompts[1], 10),
            planned(6, prompts[2], 8),
        ];
        plan[0].cancel_at = Some(4);
        let got = run(&model, &device, 2, StepMode::Captured, &plan);
        // Admission emits the first token, each of the four steps one more.
        assert_eq!(got[0].len(), 5, "cancelled before its sixth token");
        let alone0 = greedy_decode(&model, prompts[0], 10, &device, StepMode::Dynamic);
        assert_eq!(got[0], alone0[..5], "the cancelled one, up to the cancel");
        for i in [1, 2] {
            let alone = greedy_decode(
                &model,
                plan[i].prompt,
                plan[i].max_tokens,
                &device,
                StepMode::Dynamic,
            );
            assert_eq!(got[i], alone, "sequence {i}");
        }
    }

    /// A sampled sequence draws the same tokens in a batch as alone: its
    /// draws are its own (keyed by seed and position, so `generate`'s
    /// speculative drafts do not shift them), and the greedy row beside it
    /// does not touch them. Over several random toys: one that repeats
    /// itself is what makes the lone decode draft.
    #[test]
    fn seeded_sampling_in_a_batch_matches_alone() {
        // Test-only process switches (the VNNI twin, the experts-only
        // hook): held so a parallel test's flip never lands mid-compare.
        let _flex = crate::flex::registry::TEST_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let _hook = crate::nn::moe::experts_only_lock();
        let device = crate::backend::cpu_device();
        let sampled = SamplerOptions {
            temperature: 0.9,
            top_p: 0.95,
            top_k: 20,
            seed: 7,
            ..SamplerOptions::default()
        };
        let prompt: &[u32] = &[3, 14, 15, 9];
        let mut plan = [planned(0, prompt, 16), planned(1, &[5, 6], 12)];
        plan[0].opts = sampled.clone();
        for toy in 0..16 {
            let model = crate::onboard::toys::served(&device);
            let got = run(&model, &device, 2, StepMode::Captured, &plan);
            let alone = pollster::block_on(
                model.generate(prompt, 16, &sampled, &device, |_| ControlFlow::Continue(())),
            )
            .expect("decodes");
            assert_eq!(got[0], alone, "toy {toy}");
            assert_eq!(
                got[1],
                greedy_decode(&model, &[5, 6], 12, &device, StepMode::Dynamic),
                "toy {toy}"
            );
        }
    }

    /// Stepping into a kept events list reports the same events as
    /// [`Batcher::step`] and, once the list has grown to a step's width,
    /// keeps its capacity rather than allocating a new list every token.
    #[test]
    fn step_into_reuses_the_events_list() {
        let device = crate::backend::cpu_device();
        let model = crate::onboard::toys::served(&device);
        let opts = SamplerOptions::greedy();
        let prompts: [&[u32]; 3] = [&[3, 14, 15], &[9, 26, 5, 35], &[1]];
        let drive = |into: bool| {
            let mut batch = Batcher::new(&model, &device, 3, StepMode::Static).expect("static path");
            let mut out: Vec<Vec<u32>> = vec![Vec::new(); prompts.len()];
            let mut ids = Vec::new();
            for prompt in prompts {
                let adm = Admission { prompt_ids: prompt, max_tokens: 8, opts: &opts, constraint: None, cancel: None, reuse: None };
                let (id, events) = batch.admit(&model, adm).expect("admits");
                ids.push(id);
                for e in events {
                    if let Event::Token(t) = e {
                        out[ids.len() - 1].push(t);
                    }
                }
            }
            // Room for a token and a stop from every sequence: a step never
            // reports more, so a reused list never regrows.
            let mut events: Vec<(SeqId, Event)> = Vec::with_capacity(prompts.len() * 2);
            let capacity = events.capacity();
            while batch.active() > 0 {
                if into {
                    batch.step_into(&model, &mut events).expect("steps");
                    assert_eq!(events.capacity(), capacity, "the list is reused, not regrown");
                } else {
                    events = batch.step(&model).expect("steps");
                }
                for &(id, e) in &events {
                    if let Event::Token(t) = e {
                        out[ids.iter().position(|&s| s == id).expect("known id")].push(t);
                    }
                }
            }
            batch.release();
            out
        };
        assert_eq!(drive(true), drive(false));
    }

    /// Multi-chat admission, per-chat cancellation, and bucketed KV capacity
    /// reporting work cleanly alongside continuous batching.
    #[test]
    fn multi_chat_batching_and_kv_buckets_work() {
        let device = crate::backend::cpu_device();
        let model = crate::onboard::toys::served(&device);
        let opts = SamplerOptions::greedy();
        let mut batch = Batcher::new(&model, &device, 4, StepMode::Static).expect("static path");
        assert_eq!(
            batch.capture_backend(),
            crate::capture::CaptureBackend::CpuStaticOpTape
        );
        assert_eq!(batch.kv_bucket(), 0);
        assert_eq!(batch.slot_tier(), 0);
        assert_eq!(batch.active_chats(), 0);
        assert!(batch.kv_bucket_for(10, 16) >= 26);

        let adm = |prompt: &'static [u32]| Admission {
            prompt_ids: prompt,
            max_tokens: 8,
            opts: &opts,
            constraint: None,
            cancel: None,
            reuse: None,
        };
        let _ = batch.admit_for_chat(&model, 101, adm(&[3, 14, 15])).expect("chat 101 a");
        let _ = batch.admit_for_chat(&model, 101, adm(&[9, 26])).expect("chat 101 b");
        let _ = batch.admit_for_chat(&model, 202, adm(&[1, 2, 3, 4])).expect("chat 202");

        assert_eq!(batch.active(), 3);
        assert_eq!(batch.active_chats(), 2);
        assert_eq!(batch.slot_tier(), 4);
        assert!(batch.kv_bucket() > 0);

        // Cancel chat 101: both of its sequences leave; chat 202 keeps stepping.
        assert_eq!(batch.cancel_chat(101), 2);
        assert_eq!(batch.active(), 1);
        assert_eq!(batch.active_chats(), 1);
        let events = batch.step(&model).expect("chat 202 steps cleanly");
        assert!(!events.is_empty());
        batch.release();
    }
}
