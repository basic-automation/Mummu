//! Dropping switched-off neurons from memory, and reading them back.
//!
//! [`super::skip_switch::Switching`] holds an expert's original weights
//! whole so any level can be reached by narrowing again; that wholeness
//! is the price of switchability, and it is exactly what a short-memory
//! machine cannot pay for neurons that are switched off anyway. This
//! module is the other side of that bargain: the weights are held in
//! [`super::skip_down::layout`] order, so the neurons a level keeps are
//! a prefix and the switched-off tail is one run at the end — the
//! reordering the roadmap item names as the prerequisite, since one
//! neuron is smaller than the smallest piece the system can free.
//! [`Droppable::drop_tail`] frees that tail and keeps only the prefix;
//! the expert keeps running at its level (or any higher one, a shorter
//! prefix still) on the prefix alone.
//!
//! The tail is not gone for good: it is read back from the original
//! file, which was never rewritten. [`Droppable::restore_background`]
//! does that reading on a thread of its own, for when there is room
//! again; a level raised past what the prefix holds waits for the
//! restore in [`Droppable::snapshot`] rather than running at a level
//! nobody asked for. A restore is checked before it is believed: the
//! file must still be the file the weights came from ([`FileMark`] —
//! a moved file is named as moved, a changed one as changed), and the
//! reloaded weights' kept prefix must match the prefix still in memory
//! bit for bit. Either check failing leaves the expert dropped and
//! running at its level; nothing is quietly substituted.
//!
//! Expected saving, from the roadmap: on Qwen2.5-1.5B (about 1 GB)
//! 140 MB at 20% off and 240 MB at 34%, two thirds of that with only
//! gate and up dropped ([`Parts::GateUp`], the form a native k-quant
//! down weight forces until its re-quantized leg exists). Reading
//! 140 MB back at 50 to 100 ms from a fast SSD is a guess to be
//! measured. Dropping saves memory and adds no speed beyond skipping.
//!
//! What is not wired yet: no loader or placement call site drops or
//! restores on a memory-pressure signal (`onboard/place.rs` decides
//! where experts live and is where that signal belongs), and a native
//! k-quant expert's rows are not dropped here — gate and up rows
//! reorder exactly ([`super::skip_down::reorder_rows`]) but running a
//! row prefix needs the pool path, not this float one.

use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, channel};
use std::sync::{Arc, Mutex};
use std::time::SystemTime;

use burn::tensor::{Device, Tensor, TensorData};

use super::skip::Order;
use super::skip_down::{kept_prefix, layout, prefix, reorder};
use super::skip_switch::Level;
use crate::nn::{ExpertExec, ExpertWeights};

/// Which projections' tails a drop frees. `All` where the down weight
/// reorders with the rest (the float layout); `GateUp` where it cannot
/// yet (a native k-quant down), worth two thirds of the saving.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Parts {
    All,
    GateUp,
}

/// A model file as it was when the weights were read: where, how large,
/// when last written, and a hash of its first and last 64 KiB. Enough
/// to tell a moved file from a changed one without hashing gigabytes
/// on every restore; the kept-prefix comparison in the restore itself
/// is the check that the weights are the same weights.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileMark {
    pub path: PathBuf,
    pub len: u64,
    pub modified: Option<SystemTime>,
    pub edges: u64,
}

fn edges(path: &Path, len: u64) -> Result<u64, String> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    let mut mix = |bytes: &[u8]| {
        for &b in bytes {
            hash = (hash ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    let mut buf = vec![0u8; 64 * 1024];
    let head = f.read(&mut buf).map_err(|e| format!("{}: {e}", path.display()))?;
    mix(&buf[..head]);
    if len > 64 * 1024 {
        f.seek(SeekFrom::End(-(64 * 1024))).map_err(|e| format!("{}: {e}", path.display()))?;
        let tail = f.read(&mut buf).map_err(|e| format!("{}: {e}", path.display()))?;
        mix(&buf[..tail]);
    }
    Ok(hash)
}

impl FileMark {
    /// The mark of the file at `path` as it stands now.
    ///
    /// # Errors
    /// The file cannot be stat'ed or read.
    pub fn of(path: &Path) -> Result<Self, String> {
        let meta = std::fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(Self { path: path.to_path_buf(), len: meta.len(), modified: meta.modified().ok(), edges: edges(path, meta.len())? })
    }

    /// The file is still the marked one.
    ///
    /// # Errors
    /// It was moved (nothing at the path) or changed (size, writing
    /// time or edge hash differ); the error says which, by name.
    pub fn check(&self) -> Result<(), String> {
        let now = Self::of(&self.path).map_err(|_| format!("the model file {} was moved or deleted: the dropped neurons cannot be read back", self.path.display()))?;
        if now.len != self.len || now.modified != self.modified || now.edges != self.edges {
            return Err(format!("the model file {} changed since it was loaded: refusing to read dropped neurons back from different weights", self.path.display()));
        }
        Ok(())
    }
}

/// Reading one expert's original weights back from the model file, in
/// the file's own neuron order. The loader supplies it (it knows the
/// tensor names); this module only decides when it runs and whether
/// what it returns is believed.
pub type Reload = dyn Fn() -> Result<ExpertWeights, String> + Send + Sync;

enum Held {
    /// The whole expert, in layout order.
    Whole(ExpertWeights),
    /// Only the first `kept` layout neurons: gate and up cut to them,
    /// down cut to them too under [`Parts::All`] and held whole under
    /// [`Parts::GateUp`].
    Dropped { kept: usize, prefix: ExpertWeights },
}

fn tensor_bytes(weights: &ExpertWeights) -> u64 {
    [&weights.gate, &weights.up, &weights.down].iter().map(|p| (p.val().dims().iter().product::<usize>() * p.val().dtype().size()) as u64).sum()
}

fn values(weights: &ExpertWeights) -> [Vec<u32>; 3] {
    let one = |p: &burn::module::Param<Tensor<2>>| p.val().into_data().convert::<f32>().try_to_vec::<f32>().expect("weights read back").iter().map(|v| v.to_bits()).collect();
    [one(&weights.gate), one(&weights.up), one(&weights.down)]
}

/// An expert whose switched-off tail can leave memory and come back:
/// [`super::skip_switch::Switching`]'s shared [`Level`], with the
/// original held in layout order and a way back to the file it came
/// from.
pub struct Droppable {
    order: Arc<Order>,
    group: usize,
    level: Level,
    parts: Parts,
    device: Device,
    tier: crate::tier::Tier,
    mark: Option<FileMark>,
    reload: Arc<Reload>,
    held: Mutex<Held>,
    /// A background restore in flight, if one was started.
    restoring: Mutex<Option<Receiver<Result<ExpertWeights, String>>>>,
}

impl Droppable {
    /// `weights` (the file's own order) as group `group` of `order`,
    /// following `level`, resident on `device`. The weights are
    /// reordered into layout order here, once; `reload` reads the
    /// original back from the file and `mark` is that file as loaded.
    ///
    /// # Errors
    /// As [`reorder`], or the order's group is not this expert's width.
    pub fn new(weights: ExpertWeights, order: Arc<Order>, group: usize, level: Level, parts: Parts, device: Device, tier: crate::tier::Tier, mark: Option<FileMark>, reload: Arc<Reload>) -> Result<Self, String> {
        let neurons = weights.gate.val().dims()[1];
        if order.groups[group].width as usize != neurons {
            return Err(format!("group {group} has {} neurons, the expert {neurons}", order.groups[group].width));
        }
        let whole = reorder(&weights, &layout(&order, group))?;
        // Narrow once at the starting level so a form that cannot skip
        // is refused at load, not when memory runs short.
        let _ = prefix(&whole, kept_prefix(&order, group, level.get()))?;
        Ok(Self { order, group, level, parts, device, tier, mark, reload, held: Mutex::new(Held::Whole(whole)), restoring: Mutex::new(None) })
    }

    /// The level this expert will run at its next call.
    #[must_use]
    pub fn level(&self) -> f32 {
        self.level.get()
    }

    /// Whether the tail is out of memory.
    #[must_use]
    pub fn dropped(&self) -> bool {
        matches!(&*self.held.lock().expect("droppable expert lock"), Held::Dropped { .. })
    }

    /// Bytes a drop at the present level would free (0 already
    /// dropped, or at level 0 where nothing is switched off).
    #[must_use]
    pub fn droppable_bytes(&self) -> u64 {
        let held = self.held.lock().expect("droppable expert lock");
        match &*held {
            Held::Dropped { .. } => 0,
            Held::Whole(whole) => tensor_bytes(whole) - tensor_bytes(&self.cut(whole, kept_prefix(&self.order, self.group, self.level.get())).expect("a level this expert can run")),
        }
    }

    /// The prefix form of `whole` at `kept` neurons, honouring
    /// [`Parts`]: under `GateUp` the down weight stays whole.
    fn cut(&self, whole: &ExpertWeights, kept: usize) -> Result<ExpertWeights, String> {
        let cut = prefix(whole, kept)?;
        Ok(match self.parts {
            Parts::All => cut,
            Parts::GateUp => ExpertWeights { gate: cut.gate, up: cut.up, down: whole.down.clone(), act: whole.act },
        })
    }

    /// Free the switched-off tail at the present level. The expert
    /// keeps running on the prefix; raising the level past it reads
    /// the tail back (see [`Self::snapshot`]). At level 0 there is no
    /// tail and nothing happens. Returns the bytes freed.
    ///
    /// # Errors
    /// The level empties the group — refused beforehand by
    /// [`Level::set_checked`]; the router leg owns that case.
    pub fn drop_tail(&self) -> Result<u64, String> {
        let kept = kept_prefix(&self.order, self.group, self.level.get());
        let mut held = self.held.lock().expect("droppable expert lock");
        match &*held {
            Held::Dropped { .. } => Ok(0),
            Held::Whole(whole) => {
                if kept == 0 {
                    return Err(format!("level {} empties group {}: nothing to keep", self.level.get(), self.group));
                }
                let prefix = self.cut(whole, kept)?;
                let freed = tensor_bytes(whole) - tensor_bytes(&prefix);
                *held = Held::Dropped { kept, prefix };
                Ok(freed)
            }
        }
    }

    /// [`Self::drop_tail`] when memory is short: `free` bytes free
    /// against a `floor` the caller wants kept. Returns the bytes
    /// freed, 0 when there was room enough.
    ///
    /// # Errors
    /// As [`Self::drop_tail`].
    pub fn drop_if_short(&self, free: u64, floor: u64) -> Result<u64, String> {
        if free >= floor { Ok(0) } else { self.drop_tail() }
    }

    /// Start reading the tail back on a thread of its own, for when
    /// there is room again or the level is about to rise. A restore
    /// already in flight is left to finish; a whole expert needs none.
    pub fn restore_background(&self) {
        if !self.dropped() {
            return;
        }
        let mut restoring = self.restoring.lock().expect("droppable expert lock");
        if restoring.is_some() {
            return;
        }
        let (send, recv) = channel();
        let (mark, reload) = (self.mark.clone(), Arc::clone(&self.reload));
        std::thread::spawn(move || {
            let read = mark.as_ref().map_or(Ok(()), FileMark::check).and_then(|()| reload());
            let _ = send.send(read);
        });
        *restoring = Some(recv);
    }

    /// Install a finished background restore, if one has finished.
    /// Returns whether the expert is whole again.
    ///
    /// # Errors
    /// The file was moved or changed, the read failed, or the
    /// reloaded weights are not the weights that were dropped; the
    /// expert stays dropped and running either way.
    pub fn poll_restore(&self) -> Result<bool, String> {
        let recv = self.restoring.lock().expect("droppable expert lock").take();
        let Some(recv) = recv else { return Ok(!self.dropped()) };
        match recv.try_recv() {
            Ok(read) => self.install(read?),
            Err(std::sync::mpsc::TryRecvError::Empty) => {
                *self.restoring.lock().expect("droppable expert lock") = Some(recv);
                Ok(false)
            }
            Err(std::sync::mpsc::TryRecvError::Disconnected) => Err("the restore thread died before reading the dropped neurons back".into()),
        }
    }

    /// Read the tail back now, waiting for the read. For a level
    /// raised past the prefix, and for room returning.
    ///
    /// # Errors
    /// As [`Self::poll_restore`].
    pub fn restore(&self) -> Result<bool, String> {
        if !self.dropped() {
            return Ok(true);
        }
        self.restore_background();
        let recv = self.restoring.lock().expect("droppable expert lock").take().expect("a restore just started");
        let read = recv.recv().map_err(|_| "the restore thread died before reading the dropped neurons back".to_string())?;
        self.install(read?)
    }

    /// Believe a reloaded original only after it proves itself: same
    /// shape and activation, and its kept prefix the very values still
    /// in memory, bit for bit.
    fn install(&self, original: ExpertWeights) -> Result<bool, String> {
        let whole = reorder(&original, &layout(&self.order, self.group))?;
        let mut held = self.held.lock().expect("droppable expert lock");
        let Held::Dropped { kept, prefix } = &*held else { return Ok(true) };
        let again = self.cut(&whole, *kept)?;
        if again.act != prefix.act || values(&again) != values(prefix) {
            return Err("the weights read back are not the weights that were dropped: the model file changed under the same name".into());
        }
        *held = Held::Whole(whole);
        Ok(true)
    }

    /// The weights for the level as it stands now. A run call holds
    /// this snapshot whole, so a switch or a drop during the call
    /// lands on the next one. A level the dropped prefix cannot reach
    /// waits for the tail to be read back first.
    ///
    /// # Panics
    /// The level empties this group (switch with
    /// [`Level::set_checked`]), or the tail cannot be read back —
    /// the file moved or changed. Running at a level nobody asked
    /// for, quietly, would be worse than stopping.
    #[must_use]
    pub fn snapshot(&self) -> ExpertWeights {
        let kept = kept_prefix(&self.order, self.group, self.level.get());
        {
            let held = self.held.lock().expect("droppable expert lock");
            match &*held {
                Held::Whole(whole) => return prefix(whole, kept).expect("a level this expert can run; switch with Level::set_checked"),
                Held::Dropped { kept: have, prefix: dropped_prefix } if kept <= *have => {
                    // A shorter prefix of the prefix: gate and up cut
                    // again, down rows with them.
                    return prefix(dropped_prefix, kept).expect("a level this expert can run; switch with Level::set_checked");
                }
                Held::Dropped { .. } => {}
            }
        }
        self.restore().expect("the dropped neurons read back for a raised level");
        self.snapshot()
    }
}

impl ExpertExec for Droppable {
    fn param_ids(&self) -> Vec<burn::module::ParamId> {
        // What it owns now: the whole expert, or the prefix standing
        // in for it while the tail is in the file.
        let held = self.held.lock().expect("droppable expert lock");
        let weights = match &*held {
            Held::Whole(whole) => whole,
            Held::Dropped { prefix, .. } => prefix,
        };
        vec![weights.gate.id, weights.up.id, weights.down.id]
    }

    fn tier(&self) -> crate::tier::Tier {
        self.tier
    }

    fn resident_bytes(&self) -> u64 {
        let held = self.held.lock().expect("droppable expert lock");
        match &*held {
            Held::Whole(whole) => tensor_bytes(whole),
            Held::Dropped { prefix, .. } => tensor_bytes(prefix),
        }
    }

    fn run(&self, x: &[f32], rows: usize, hidden: usize) -> Vec<f32> {
        debug_assert_eq!(x.len(), rows * hidden);
        let xt = Tensor::<2>::from_data(TensorData::new(x.to_vec(), [rows, hidden]), (&self.device, crate::backend::float_dtype(&self.device)));
        self.snapshot().swiglu(xt).into_data().convert::<f32>().try_to_vec::<f32>().expect("expert output read back")
    }

    fn run_tensor(&self, x: Tensor<2>) -> Tensor<2> {
        let caller = x.device();
        crate::backend::move_to(self.run_tensor_resident(x), &caller)
    }

    fn run_tensor_resident(&self, x: Tensor<2>) -> Tensor<2> {
        self.snapshot().swiglu(crate::backend::move_to(x, &self.device))
    }

    fn copy_to(&self, device: &Device) -> Option<Arc<dyn ExpertExec>> {
        // A copy shares the level, the mark and the way back to the
        // file; a dropped expert has no whole weights to copy, and
        // the pool keeps it where it is until it is whole again.
        let held = self.held.lock().expect("droppable expert lock");
        let Held::Whole(whole) = &*held else { return None };
        let copied = Self {
            order: Arc::clone(&self.order),
            group: self.group,
            level: self.level.clone(),
            parts: self.parts,
            device: device.clone(),
            tier: self.tier,
            mark: self.mark.clone(),
            reload: Arc::clone(&self.reload),
            held: Mutex::new(Held::Whole(whole.copied_to(device))),
            restoring: Mutex::new(None),
        };
        Some(Arc::new(copied))
    }

    fn on_host(&self) -> bool {
        crate::backend::is_flex(&self.device)
    }

    fn resident_on(&self, device: &Device) -> bool {
        self.device == *device
    }
}

#[cfg(test)]
mod tests {
    use super::super::skip::Group;
    use super::*;
    use crate::nn::Activation;
    use mummu_num::f32_from_usize;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn weights(device: &Device) -> ExpertWeights {
        // [hidden 3, neurons 5] gate/up, [5, 3] down; no two alike.
        let t = |seed: f32, dims: [usize; 2]| {
            let n = dims[0] * dims[1];
            burn::module::Param::from_tensor(Tensor::<2>::from_data(TensorData::new((0..n).map(|i| ((f32_from_usize(i) + seed) % 7.0 - 3.0) * 0.25).collect::<Vec<_>>(), dims), device))
        };
        ExpertWeights { gate: t(0.0, [3, 5]), up: t(2.0, [3, 5]), down: t(4.0, [5, 3]), act: Activation::Silu }
    }

    fn order() -> Arc<Order> {
        Arc::new(Order::new(vec![Group { width: 5, order: vec![3, 0, 4] }]).expect("a sound order"))
    }

    fn tier() -> crate::tier::Tier {
        crate::tier::Tier { device: 0, precision: crate::pack::Precision::F32 }
    }

    fn droppable(device: &Device, level: Level, parts: Parts, mark: Option<FileMark>) -> (Droppable, ExpertWeights, Arc<AtomicUsize>) {
        let original = weights(device);
        let (kept, reads) = (original.clone(), Arc::new(AtomicUsize::new(0)));
        let counted = Arc::clone(&reads);
        let reload: Arc<Reload> = Arc::new(move || {
            counted.fetch_add(1, Ordering::Relaxed);
            Ok(kept.clone())
        });
        let expert = Droppable::new(original.clone(), order(), 0, level, parts, device.clone(), tier(), mark, reload).expect("a droppable expert");
        (expert, original, reads)
    }

    #[test]
    fn a_drop_and_reload_gives_back_the_original_bit_for_bit() {
        let device = crate::backend::cpu_device();
        let level = Level::new(0.4);
        let (expert, original, reads) = droppable(&device, level.clone(), Parts::All, None);
        let x = [0.5, -1.0, 2.0];
        let whole_bytes = expert.resident_bytes();
        assert_eq!(expert.droppable_bytes(), whole_bytes * 2 / 5, "two of five neurons, all three projections");

        // Room enough: no drop. Short: the tail goes, the level runs
        // on the prefix and answers what it answered whole.
        assert_eq!(expert.drop_if_short(1 << 30, 1 << 20).expect("room enough"), 0);
        let at_level = expert.run(&x, 1, 3);
        assert_eq!(expert.drop_if_short(0, 1 << 20).expect("short"), whole_bytes * 2 / 5);
        assert!(expert.dropped());
        assert_eq!(expert.resident_bytes(), whole_bytes * 3 / 5);
        assert_eq!(expert.run(&x, 1, 3), at_level, "the prefix answers as the whole did at this level");
        assert_eq!(reads.load(Ordering::Relaxed), 0, "nothing read back yet");

        // A higher level is a shorter prefix of the prefix; no read.
        level.set(0.6);
        assert_eq!(expert.snapshot().gate.val().dims(), [3, 2]);
        assert_eq!(reads.load(Ordering::Relaxed), 0);

        // Room again: read back in the background, then level 0 is
        // the original itself, values and answers bit for bit.
        expert.restore_background();
        while !expert.poll_restore().expect("the restore lands") {
            std::thread::yield_now();
        }
        assert!(!expert.dropped());
        assert_eq!(expert.resident_bytes(), whole_bytes);
        level.set(0.0);
        assert_eq!(values(&expert.snapshot()), values(&reorder(&original, &layout(&order(), 0)).expect("reorders")), "the original in layout order");
        let want = original.swiglu(Tensor::<2>::from_data(TensorData::new(x.to_vec(), [1, 3]), &device)).into_data().convert::<f32>().try_to_vec::<f32>().expect("read back");
        assert_eq!(expert.run(&x, 1, 3), want, "level 0 answers as the untouched expert");
    }

    #[test]
    fn raising_the_level_reads_the_tail_back_and_gate_up_is_two_thirds() {
        let device = crate::backend::cpu_device();
        let level = Level::new(0.4);
        let (expert, _original, reads) = droppable(&device, level.clone(), Parts::GateUp, None);
        let whole_bytes = expert.resident_bytes();
        assert_eq!(expert.droppable_bytes(), whole_bytes * 2 / 5 * 2 / 3, "gate and up only: two thirds of the saving");
        expert.drop_tail().expect("drops");
        assert_eq!(expert.snapshot().down.val().dims(), [3, 3], "down rows cut at run time from the whole down");

        // Raised past the prefix: the snapshot waits for the read.
        level.set(0.0);
        assert_eq!(expert.snapshot().gate.val().dims(), [3, 5]);
        assert!(!expert.dropped());
        assert_eq!(reads.load(Ordering::Relaxed), 1, "read back once");
    }

    #[test]
    fn a_moved_or_changed_file_is_named_and_the_expert_keeps_running() {
        let device = crate::backend::cpu_device();
        let path = std::env::temp_dir().join(format!("mummu-skip-drop-{}.gguf", std::process::id()));
        std::fs::write(&path, b"the model as loaded").expect("writes");
        let mark = FileMark::of(&path).expect("marks");
        let level = Level::new(0.4);
        let (expert, _original, _reads) = droppable(&device, level, Parts::All, Some(mark));
        let x = [0.5, -1.0, 2.0];
        let at_level = expert.run(&x, 1, 3);
        expert.drop_tail().expect("drops");

        std::fs::write(&path, b"a different model entirely, longer").expect("rewrites");
        let changed = expert.restore().expect_err("changed is refused");
        assert!(changed.contains("changed"), "{changed}");
        assert!(expert.dropped(), "still dropped, not quietly substituted");
        assert_eq!(expert.run(&x, 1, 3), at_level, "and still running at its level");

        std::fs::remove_file(&path).expect("removes");
        let moved = expert.restore().expect_err("moved is refused");
        assert!(moved.contains("moved"), "{moved}");
        assert_eq!(expert.run(&x, 1, 3), at_level);
    }
}
