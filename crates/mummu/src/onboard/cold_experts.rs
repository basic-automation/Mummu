//! Dropping whole experts a conversation is not using, and reloading one
//! when it is chosen.
//!
//! On Qwen4 nearly all weights are in experts and a token uses 8 of 256
//! per layer, so a conversation's working set is a small part of the
//! model at any moment — but which part drifts as the topic does, and
//! over a long conversation it can cover most of the bank. Trimming
//! neurons frees a share of every expert; dropping
//! whole experts frees all of the ones this conversation is not
//! touching, at the cost of a wait on a miss: the first token that
//! chooses a dropped expert pays its reload before it can run. Nothing
//! about the answers changes — a reload is the original expert read
//! again, so a miss is slower, never different. That is the whole
//! bargain, and it is why no quality question attaches to this item
//! the way it does to switching neurons off.
//!
//! [`ColdExpert`] is the mechanism: an [`ExpertExec`] that may hold
//! nothing. Dropped, it reports zero resident bytes and offers none of
//! the grouped-kernel hooks, so no kernel that runs experts beside
//! each other can include it by accident; chosen, it reloads through
//! its loader and runs exactly as the resident expert would. The
//! loader is the contract that makes dropping free anything: it must
//! re-read the expert from the model file (or a mapping of it), never
//! capture the resident weights — a loader holding the weights would
//! keep every byte it pretends to free. A reload that fails panics
//! naming the expert rather than running something else quietly: the
//! router chose this expert, and no substitute is the same answer.
//!
//! [`Conversation`] is the policy: which experts this conversation has
//! chosen, and when. The pool's own hit counters are cumulative over
//! the process, which is the placement planner's question; a
//! conversation's working set is a different one, so it is counted
//! here, per conversation. Two ways to spend it:
//! [`Conversation::drop_idle`] drops every expert untouched for a
//! stretch of tokens (never-used ones only once the conversation has
//! run long enough for "never" to mean something), and
//! [`Conversation::fit_budget`] drops coldest-first until the resident
//! experts fit a byte budget. Experts chosen for the token in flight
//! are protected by the caller naming them — dropping an expert the
//! current token is about to run would buy its reload back at once.
//! Always-on experts are never candidates: they are not routed, every
//! token runs them, and they do not belong in the grid this policy
//! sees.
//!
//! What is not wired yet: no loader or placement call site installs
//! these in the pool (`onboard/place.rs` decides where experts live
//! today, by tier, for the process; this is the per-conversation layer
//! above that), a dropped expert takes no part in grouped or banked
//! kernels even after reload until the pool rebuilds its row bank
//! around it, and the miss wait on a real Qwen4 file — reload bytes
//! over storage speed, against the memory freed — is unmeasured.
//! Prefetching a likely miss ahead of its token is the neighbouring
//! roadmap item, not this one.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use burn::tensor::Tensor;

use crate::nn::ExpertExec;

/// How a dropped expert comes back: re-read from the model file.
/// Must not capture the resident weights (see the module docs).
pub type Loader = Arc<dyn Fn() -> Result<Arc<dyn ExpertExec>, String> + Send + Sync>;

/// One routed expert that may be dropped whole and reloaded on choice.
pub struct ColdExpert {
    name: String,
    tier: crate::tier::Tier,
    /// Resident bytes when loaded, known before any load so a budget
    /// can be planned against dropped experts too.
    bytes: u64,
    loader: Loader,
    inner: Mutex<Option<Arc<dyn ExpertExec>>>,
    misses: AtomicU64,
    drops: AtomicU64,
}

impl ColdExpert {
    /// An expert called `name` (for the reload-failure message),
    /// resident at `tier` and `bytes` when loaded, coming back through
    /// `loader`. `resident` is the already-loaded executor, or `None`
    /// to start dropped — a model too large to load whole starts that
    /// way and pays each expert's first use as a miss.
    #[must_use]
    pub fn new(name: String, tier: crate::tier::Tier, bytes: u64, loader: Loader, resident: Option<Arc<dyn ExpertExec>>) -> Self {
        Self { name, tier, bytes, loader, inner: Mutex::new(resident), misses: AtomicU64::new(0), drops: AtomicU64::new(0) }
    }

    /// Is it in memory right now?
    #[must_use]
    pub fn is_resident(&self) -> bool {
        self.inner.lock().unwrap_or_else(std::sync::PoisonError::into_inner).is_some()
    }

    /// Bytes it holds when loaded, dropped or not.
    #[must_use]
    pub const fn full_bytes(&self) -> u64 {
        self.bytes
    }

    /// Times a choice found it dropped and waited for the reload.
    #[must_use]
    pub fn misses(&self) -> u64 {
        self.misses.load(Ordering::Relaxed)
    }

    /// Times it was dropped while resident.
    #[must_use]
    pub fn drops(&self) -> u64 {
        self.drops.load(Ordering::Relaxed)
    }

    /// Free it whole. Returns the bytes freed; already dropped frees
    /// nothing and is not counted again. A run already holding the
    /// executor finishes on it — the free lands when that run does.
    pub fn drop_now(&self) -> u64 {
        let taken = self.inner.lock().unwrap_or_else(std::sync::PoisonError::into_inner).take();
        if taken.is_some() {
            self.drops.fetch_add(1, Ordering::Relaxed);
            self.bytes
        } else {
            0
        }
    }

    /// The resident executor, reloading first if dropped. The wait on
    /// a miss is this call.
    ///
    /// # Panics
    /// The loader failed: the router chose this expert and there is no
    /// honest substitute, so the failure is named, not papered over.
    pub fn ensure(&self) -> Arc<dyn ExpertExec> {
        let mut inner = self.inner.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(expert) = &*inner {
            return Arc::clone(expert);
        }
        self.misses.fetch_add(1, Ordering::Relaxed);
        let expert = (self.loader)().unwrap_or_else(|e| panic!("reloading dropped expert {}: {e}", self.name));
        *inner = Some(Arc::clone(&expert));
        expert
    }

    fn resident(&self) -> Option<Arc<dyn ExpertExec>> {
        self.inner.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone()
    }
}

impl ExpertExec for ColdExpert {
    fn param_ids(&self) -> Vec<burn::module::ParamId> {
        self.resident().map_or_else(Vec::new, |e| e.param_ids())
    }

    fn tier(&self) -> crate::tier::Tier {
        self.tier
    }

    fn resident_bytes(&self) -> u64 {
        if self.is_resident() { self.bytes } else { 0 }
    }

    fn run(&self, x: &[f32], rows: usize, hidden: usize) -> Vec<f32> {
        self.ensure().run(x, rows, hidden)
    }

    fn run_tensor(&self, x: Tensor<2>) -> Tensor<2> {
        self.ensure().run_tensor(x)
    }

    fn run_tensor_resident(&self, x: Tensor<2>) -> Tensor<2> {
        self.ensure().run_tensor_resident(x)
    }

    fn device_bytes(&self) -> u64 {
        self.bytes
    }

    /// A copy is a use: it reloads first, then copies as the resident
    /// expert would.
    fn copy_to(&self, device: &burn::tensor::Device) -> Option<Arc<dyn ExpertExec>> {
        self.ensure().copy_to(device)
    }

    fn on_host(&self) -> bool {
        self.resident().is_some_and(|e| e.on_host())
    }

    fn resident_on(&self, device: &burn::tensor::Device) -> bool {
        self.resident().is_some_and(|e| e.resident_on(device))
    }

    // The grouped hooks delegate only while resident. Dropped, they
    // answer `None`, so a kernel running experts beside each other
    // cannot include a dropped expert and read weights that are not
    // there; the per-expert path reloads and runs it exactly. The
    // bank/packed hooks stay `None` even resident — they hand out
    // references into the executor, which a reloadable wrapper cannot
    // lend — so a cold expert never joins a row bank.
    fn host_twins(&self) -> Option<[Arc<crate::flex::kernels::PackedQ4>; 3]> {
        self.resident().and_then(|e| e.host_twins())
    }

    fn act(&self) -> Option<crate::nn::Activation> {
        self.resident().and_then(|e| e.act())
    }

    fn kquant_sites(&self) -> Option<[Arc<crate::nn::kquant::Site>; 3]> {
        self.resident().and_then(|e| e.kquant_sites())
    }
}

/// What one drop pass did, in the open: how many experts went, what
/// they freed, and what is still resident afterwards.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Report {
    pub dropped: usize,
    pub freed_bytes: u64,
    pub resident_bytes: u64,
    /// Resident bytes still over the budget asked for (0 when the
    /// budget was met, or none was asked).
    pub still_over: u64,
}

/// One conversation's expert choices: per layer and expert, how often
/// chosen and at which token last. Counted here rather than read from
/// the pool because the pool's counters span every conversation the
/// process has served.
pub struct Conversation {
    uses: Vec<Vec<u64>>,
    last: Vec<Vec<Option<u64>>>,
}

impl Conversation {
    /// A conversation over a model with `shape[layer]` routed experts
    /// in each layer. Always-on experts are not in the shape.
    #[must_use]
    pub fn new(shape: &[usize]) -> Self {
        Self { uses: shape.iter().map(|&n| vec![0; n]).collect(), last: shape.iter().map(|&n| vec![None; n]).collect() }
    }

    /// The router chose `chosen` in `layer` at token `token`.
    pub fn note(&mut self, layer: usize, chosen: &[usize], token: u64) {
        for &e in chosen {
            if let Some(u) = self.uses.get_mut(layer).and_then(|row| row.get_mut(e)) {
                *u += 1;
                self.last[layer][e] = Some(token);
            }
        }
    }

    /// Resident bytes over the whole grid right now.
    #[must_use]
    pub fn resident_bytes(grid: &[Vec<Arc<ColdExpert>>]) -> u64 {
        grid.iter().flatten().map(|e| e.resident_bytes()).sum()
    }

    /// Drop every resident expert untouched for `idle_for` tokens as
    /// of token `now`. An expert this conversation has never chosen
    /// counts as untouched since token 0, so it only drops once the
    /// conversation itself is `idle_for` tokens old — before that,
    /// "never" is not evidence yet. `protect` names experts chosen
    /// for the token in flight, kept whatever their history.
    pub fn drop_idle(&self, grid: &[Vec<Arc<ColdExpert>>], now: u64, idle_for: u64, protect: &[(usize, usize)]) -> Report {
        let mut report = Report { dropped: 0, freed_bytes: 0, resident_bytes: 0, still_over: 0 };
        for (layer, row) in grid.iter().enumerate() {
            for (e, expert) in row.iter().enumerate() {
                let idle = match self.last.get(layer).and_then(|r| r.get(e)).copied().flatten() {
                    Some(last) => now.saturating_sub(last) >= idle_for,
                    None => now >= idle_for,
                };
                if idle && !protect.contains(&(layer, e)) {
                    let freed = expert.drop_now();
                    if freed > 0 {
                        report.dropped += 1;
                        report.freed_bytes += freed;
                    }
                }
            }
        }
        report.resident_bytes = Self::resident_bytes(grid);
        report
    }

    /// Drop resident experts, coldest first, until the grid's resident
    /// bytes fit `budget` or nothing droppable is left. Coldest is:
    /// never chosen this conversation, then longest untouched, then
    /// fewest choices, then largest — the expert whose absence the
    /// conversation is least likely to notice, freeing the most when
    /// it is noticed least. `protect` is kept even over budget, and
    /// the report says by how much.
    pub fn fit_budget(&self, grid: &[Vec<Arc<ColdExpert>>], budget: u64, protect: &[(usize, usize)]) -> Report {
        let mut resident = Self::resident_bytes(grid);
        let mut cold: Vec<(usize, usize)> = grid
            .iter()
            .enumerate()
            .flat_map(|(layer, row)| row.iter().enumerate().map(move |(e, _)| (layer, e)))
            .filter(|&(layer, e)| grid[layer][e].is_resident() && !protect.contains(&(layer, e)))
            .collect();
        let key = |&(layer, e): &(usize, usize)| {
            let last = self.last.get(layer).and_then(|r| r.get(e)).copied().flatten();
            let uses = self.uses.get(layer).and_then(|r| r.get(e)).copied().unwrap_or(0);
            // Never chosen sorts before any last-use token; then oldest,
            // then fewest uses, then largest (negated for ascending sort).
            (last.is_some(), last.unwrap_or(0), uses, std::cmp::Reverse(grid[layer][e].full_bytes()))
        };
        cold.sort_by_key(key);
        let mut report = Report { dropped: 0, freed_bytes: 0, resident_bytes: 0, still_over: 0 };
        for (layer, e) in cold {
            if resident <= budget {
                break;
            }
            let freed = grid[layer][e].drop_now();
            if freed > 0 {
                report.dropped += 1;
                report.freed_bytes += freed;
                resident -= freed;
            }
        }
        report.resident_bytes = Self::resident_bytes(grid);
        report.still_over = report.resident_bytes.saturating_sub(budget);
        report
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    use burn::module::Param;
    use burn::tensor::{Device, TensorData};

    use crate::nn::{Activation, ExpertWeights};

    /// A plain float expert, as the pool runs one by itself.
    struct Toy {
        weights: ExpertWeights,
        device: Device,
        tier: crate::tier::Tier,
        bytes: u64,
    }

    impl ExpertExec for Toy {
        fn param_ids(&self) -> Vec<burn::module::ParamId> {
            vec![self.weights.gate.id, self.weights.up.id, self.weights.down.id]
        }
        fn tier(&self) -> crate::tier::Tier {
            self.tier
        }
        fn resident_bytes(&self) -> u64 {
            self.bytes
        }
        fn run(&self, x: &[f32], rows: usize, hidden: usize) -> Vec<f32> {
            let xt = Tensor::<2>::from_data(TensorData::new(x.to_vec(), [rows, hidden]), (&self.device, crate::backend::float_dtype(&self.device)));
            self.weights.swiglu(xt).into_data().convert::<f32>().try_to_vec::<f32>().expect("expert output read back")
        }
        fn act(&self) -> Option<Activation> {
            Some(self.weights.act)
        }
    }

    fn tier() -> crate::tier::Tier {
        crate::tier::Tier { device: 0, precision: crate::pack::Precision::F32 }
    }

    /// A cold expert whose "file" is its three weight tables, re-read
    /// (rebuilt) on every reload; `loads` counts the reads.
    fn cold(name: &str, seed: f32, loads: &Arc<AtomicUsize>) -> Arc<ColdExpert> {
        let device = crate::backend::cpu_device();
        let table = |seed: f32, dims: [usize; 2]| -> Vec<f32> { (0..dims[0] * dims[1]).map(|i| ((i as f32 + seed) % 7.0 - 3.0) * 0.25).collect() };
        let file = [table(seed, [3, 5]), table(seed + 2.0, [3, 5]), table(seed + 4.0, [5, 3])];
        let bytes: u64 = file.iter().map(|t| (t.len() * 4) as u64).sum();
        let loads = Arc::clone(loads);
        let loader: Loader = Arc::new(move || {
            loads.fetch_add(1, Ordering::Relaxed);
            let p = |values: &[f32], dims: [usize; 2]| Param::from_tensor(Tensor::<2>::from_data(TensorData::new(values.to_vec(), dims), &device));
            let weights = ExpertWeights { gate: p(&file[0], [3, 5]), up: p(&file[1], [3, 5]), down: p(&file[2], [5, 3]), act: Activation::Silu };
            Ok(Arc::new(Toy { weights, device: device.clone(), tier: tier(), bytes }) as Arc<dyn ExpertExec>)
        });
        let resident = loader().expect("the file reads");
        Arc::new(ColdExpert::new(name.into(), tier(), bytes, loader, Some(resident)))
    }

    #[test]
    fn a_dropped_expert_reloads_exactly_when_chosen() {
        let loads = Arc::new(AtomicUsize::new(0));
        let expert = cold("layer 0 expert 3", 0.0, &loads);
        let x = [0.5, -1.0, 2.0];
        let want = expert.run(&x, 1, 3);
        assert_eq!(expert.misses(), 0, "resident from the start");
        let full = expert.full_bytes();
        assert_eq!(expert.resident_bytes(), full);
        assert_eq!(expert.drop_now(), full, "the whole expert is freed");
        assert_eq!(expert.drop_now(), 0, "already dropped frees nothing");
        assert_eq!(expert.drops(), 1);
        assert!(!expert.is_resident());
        assert_eq!(expert.resident_bytes(), 0);
        assert!(expert.act().is_none(), "no grouped kernel may include a dropped expert");
        assert!(expert.param_ids().is_empty(), "it owns nothing while dropped");
        assert_eq!(expert.run(&x, 1, 3), want, "the reload answers as the original, bit for bit");
        assert_eq!(expert.misses(), 1, "one wait, on the miss");
        assert_eq!(loads.load(Ordering::Relaxed), 2, "the first load and the reload");
        assert_eq!(expert.resident_bytes(), full);
        assert_eq!(expert.act(), Some(Activation::Silu), "resident again, hooks delegate");
        assert_eq!(expert.run(&x, 1, 3), want);
        assert_eq!(expert.misses(), 1, "no second wait while resident");
    }

    #[test]
    fn a_conversation_drops_what_it_is_not_using() {
        let loads = Arc::new(AtomicUsize::new(0));
        // Two layers of four experts; the conversation uses two of them.
        let grid: Vec<Vec<Arc<ColdExpert>>> = (0..2).map(|l| (0..4).map(|e| cold(&format!("layer {l} expert {e}"), (l * 4 + e) as f32, &loads)).collect()).collect();
        let one = grid[0][0].full_bytes();
        let mut chat = Conversation::new(&[4, 4]);
        for token in 0..10 {
            chat.note(0, &[1], token);
            chat.note(1, &[2], token);
        }
        // Too young to judge the never-used: nothing drops at token 5
        // with an idle stretch of 8, and the used ones are fresh anyway.
        let early = chat.drop_idle(&grid, 5, 8, &[]);
        assert_eq!(early.dropped, 0, "never-used is not evidence yet");
        // At token 20 the used pair has been idle 11 tokens and the
        // rest never ran: all but the protected one drop.
        let report = chat.drop_idle(&grid, 20, 8, &[(0, 1)]);
        assert_eq!(report.dropped, 7);
        assert_eq!(report.freed_bytes, 7 * one);
        assert_eq!(report.resident_bytes, one, "only the protected expert stays");
        assert!(grid[0][1].is_resident(), "the token in flight keeps its expert");
        // The conversation turns to a dropped expert: a miss, then exact.
        let x = [0.25, 0.5, -0.75];
        let want = cold("fresh", 6.0, &loads).run(&x, 1, 3);
        assert_eq!(grid[1][2].run(&x, 1, 3), want, "layer 1 expert 2 is seed 6, reloaded whole");
        assert_eq!(grid[1][2].misses(), 1);
    }

    #[test]
    fn a_budget_drops_coldest_first_and_says_what_is_left_over() {
        let loads = Arc::new(AtomicUsize::new(0));
        let grid: Vec<Vec<Arc<ColdExpert>>> = vec![(0..4).map(|e| cold(&format!("expert {e}"), e as f32, &loads)).collect()];
        let one = grid[0][0].full_bytes();
        let mut chat = Conversation::new(&[4]);
        chat.note(0, &[0], 100); // freshest
        chat.note(0, &[1], 10); // untouched longest
        // Expert 2 never chosen; expert 3 protected for this token.
        let report = chat.fit_budget(&grid, 2 * one, &[(0, 3)]);
        assert_eq!(report.dropped, 2, "never-used first, then longest untouched");
        assert!(!grid[0][2].is_resident() && !grid[0][1].is_resident());
        assert!(grid[0][0].is_resident() && grid[0][3].is_resident(), "fresh and protected stay");
        assert_eq!(report.resident_bytes, 2 * one);
        assert_eq!(report.still_over, 0);
        // A budget under the protected expert alone cannot be met, and
        // the report says so instead of dropping the token's expert.
        let tight = chat.fit_budget(&grid, one / 2, &[(0, 3)]);
        assert_eq!(tight.dropped, 1, "the fresh one goes; the protected one does not");
        assert!(grid[0][3].is_resident());
        assert_eq!(tight.still_over, one - one / 2);
    }

    #[test]
    #[should_panic(expected = "reloading dropped expert layer 9 expert 9: file moved")]
    fn a_failed_reload_is_named_not_substituted() {
        let loader: Loader = Arc::new(|| Err("file moved".into()));
        let expert = ColdExpert::new("layer 9 expert 9".into(), tier(), 1024, loader, None);
        let _ = expert.run(&[0.0], 1, 1);
    }
}
