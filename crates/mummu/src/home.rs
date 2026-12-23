//! One device stream for everything a served model does.
//!
//! cubecl gives every OS thread its own stream. Weights belong to the stream
//! of the thread that loaded them, and a launch that reads another stream's
//! buffer is followed by a fence on the launching stream. While that stream
//! records a decode step ([`crate::capture`]) CUDA forbids the fence: the
//! recording is invalidated, cubecl's cleanup thread dies on the captured
//! event, and every later launch that crosses streams panics.
//!
//! A server answers each request on whichever thread is free, so it hits
//! this whenever that is not the thread that loaded the model. [`HOME`]
//! gives the served model one stream whatever the thread: load it, decode
//! with it and move its layers inside [`Home::run`] / [`Home::poll_on`].
//!
//! One thread at a time: a launch from a second thread would land inside the
//! first one's recording. The lock is held while a closure runs or a future
//! is polled, never across an `.await`, and one thread may nest it.

use std::cell::Cell;
use std::future::Future;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};

use cubecl_environment::stream::StreamId;

/// A device stream that belongs to a model, not to a thread.
pub struct Home {
    stream: OnceLock<StreamId>,
    turn: Mutex<()>,
}

/// The served model's stream.
pub static HOME: Home = Home::new();

/// Set once a served model has gone onto an accelerator.
static CARD_TAKEN: AtomicBool = AtomicBool::new(false);

/// A served model is on the accelerator from here on: nothing beside it may
/// use the card on its own account. cubecl folds every thread's stream onto a
/// few device streams by its number, so a launch of any other thread can land
/// inside a recording whatever it reads: a background tune trying its experts
/// on the card invalidated the served model's (2026-12-22).
pub fn take_card() {
    CARD_TAKEN.store(true, Ordering::Relaxed);
}

/// Has a served model taken the accelerator ([`take_card`])?
#[must_use]
pub fn card_is_taken() -> bool {
    CARD_TAKEN.load(Ordering::Relaxed)
}

thread_local! {
    /// The home this thread is inside of (its address), for nesting.
    static INSIDE: Cell<usize> = const { Cell::new(0) };
}

/// Restores what the thread was inside of, then gives the turn back; on
/// unwind too.
struct Inside<'a> {
    before: usize,
    _turn: Option<MutexGuard<'a, ()>>,
}

impl Drop for Inside<'_> {
    fn drop(&mut self) {
        INSIDE.set(self.before);
    }
}

impl Home {
    #[must_use]
    pub const fn new() -> Self {
        Self { stream: OnceLock::new(), turn: Mutex::new(()) }
    }

    /// Run `f` with all its device work on this stream.
    pub fn run<T>(&self, f: impl FnOnce() -> T) -> T {
        let me = std::ptr::from_ref(self) as usize;
        let before = INSIDE.get();
        let turn = (before != me).then(|| self.turn.lock().unwrap_or_else(PoisonError::into_inner));
        let _inside = Inside { before, _turn: turn };
        INSIDE.set(me);
        self.stream.get_or_init(StreamId::allocate).executes(f)
    }

    /// [`Self::run`] around every poll of `fut`.
    pub async fn poll_on<T>(&self, fut: impl Future<Output = T>) -> T {
        let mut fut = std::pin::pin!(fut);
        std::future::poll_fn(|cx| self.run(|| fut.as_mut().poll(cx))).await
    }
}

impl Default for Home {
    fn default() -> Self {
        Self::new()
    }
}

/// The stream the calling thread's device work goes to now.
pub(crate) fn current_stream() -> u64 {
    StreamId::current().value
}

/// Run `f` with its device work on `stream` ([`current_stream`]): how work
/// that moves to another thread while its caller waits stays on the
/// caller's stream.
pub(crate) fn on_stream<T>(stream: u64, f: impl FnOnce() -> T) -> T {
    StreamId { value: stream }.executes(f)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn every_thread_shares_the_homes_stream_and_gets_its_own_back() {
        let home = Home::new();
        let own = current_stream();
        let here = home.run(current_stream);
        assert_ne!(here, own);
        let there = std::thread::scope(|s| s.spawn(|| home.run(current_stream)).join().unwrap());
        assert_eq!(here, there);
        assert_eq!(pollster::block_on(home.poll_on(async { current_stream() })), here);
        assert_eq!(current_stream(), own);
    }

    /// A graph's tuned pool runs its forwards on other threads: what they
    /// put on the device is still the caller's.
    #[test]
    fn a_graph_on_its_own_pool_stays_on_the_callers_stream() {
        let (home, seen) = (Home::new(), std::sync::Mutex::new(Vec::new()));
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        let here = home.run(|| {
            let stream = current_stream();
            pool.install(|| on_stream(stream, || seen.lock().unwrap().push(current_stream())));
            stream
        });
        assert_eq!(*seen.lock().unwrap(), [here]);
        assert_ne!(pool.install(current_stream), here, "and the worker gets its own back");
    }

    #[test]
    fn it_nests_on_one_thread_and_survives_a_panic() {
        let home = Home::new();
        let s = home.run(|| home.run(current_stream));
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| home.run(|| panic!("x")))).is_err());
        assert_eq!(home.run(current_stream), s, "the turn was given back");
    }

    #[test]
    fn one_thread_at_a_time() {
        let (home, inside) = (Home::new(), AtomicUsize::new(0));
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    for _ in 0..200 {
                        home.run(|| {
                            assert_eq!(inside.fetch_add(1, Ordering::SeqCst), 0);
                            std::thread::yield_now();
                            inside.fetch_sub(1, Ordering::SeqCst);
                        });
                    }
                });
            }
        });
    }
}
