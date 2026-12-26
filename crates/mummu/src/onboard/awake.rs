//! The threads that feed the card, kept from falling asleep while a step
//! stops at the host.
//!
//! cubecl and burn's fusion each hand their work to a thread of their own.
//! One that finds nothing to do spins for a moment and then sleeps in steps
//! of 150 us (`cubecl_common::device_handle`, `SLEEP_STEP_SERVER`), which is
//! right for a card that has work queued or none coming. A step with experts
//! at home is neither: at every such row the host computes for some 600 us
//! and the card waits for its sum, so both threads are asleep whenever it is
//! ready, some thirty times per token. While a guard of [`keep`] lives, a
//! thread hands them an empty task every few microseconds.
//!
//! That thread takes a CPU, and how long the others sleep is the scheduler's
//! business, so whether a graph's steps run with it is measured on them
//! ([`crate::flex::ways::Beside`]).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

use burn::tensor::Device;

/// Between two empty tasks: well under the moment the threads spin.
#[cfg(feature = "cuda")]
const GAP: std::time::Duration = std::time::Duration::from_micros(15);

/// Guards alive.
static WANTED: AtomicUsize = AtomicUsize::new(0);

/// Empty tasks handed out so far.
#[cfg(all(test, feature = "cuda"))]
pub(super) static NUDGES: AtomicUsize = AtomicUsize::new(0);

/// Is `device` fed by threads [`keep`] can keep awake?
pub(super) fn has_queue(device: &Device) -> bool {
    #[cfg(feature = "cuda")]
    return crate::backend::cuda_client(device).is_some();
    #[cfg(not(feature = "cuda"))]
    {
        let _ = device;
        false
    }
}

/// Keeps the threads awake until dropped.
pub(super) struct Awake(());

pub(super) fn keep() -> Awake {
    static KEEPER: OnceLock<Option<std::thread::Thread>> = OnceLock::new();
    WANTED.fetch_add(1, Ordering::Release);
    // Without the thread steps are as fast as they were.
    let keeper = KEEPER.get_or_init(|| std::thread::Builder::new().name("mummu-awake".into()).spawn(work).ok().map(|h| h.thread().clone()));
    if let Some(t) = keeper {
        t.unpark();
    }
    Awake(())
}

impl Drop for Awake {
    fn drop(&mut self) {
        WANTED.fetch_sub(1, Ordering::Release);
    }
}

fn work() {
    loop {
        while WANTED.load(Ordering::Acquire) == 0 {
            std::thread::park();
        }
        #[cfg(feature = "cuda")]
        {
            queues::nudge();
            #[cfg(test)]
            NUDGES.fetch_add(1, Ordering::Relaxed);
            let t = std::time::Instant::now();
            while t.elapsed() < GAP {
                std::hint::spin_loop();
            }
        }
        #[cfg(not(feature = "cuda"))]
        std::thread::park();
    }
}

#[cfg(feature = "cuda")]
mod queues {
    use std::sync::{Arc, OnceLock};

    use cubecl::device::{Device as _, DeviceId, DeviceService, DeviceServiceStage, ServerUtilitiesHandle};
    use cubecl::device_handle::DeviceHandle;

    /// A service without anything in it, on the thread of each stage.
    struct Fusion;
    struct Server;

    impl DeviceService for Fusion {
        fn init(_: DeviceId) -> Self {
            Self
        }
        fn utilities(&self) -> ServerUtilitiesHandle {
            Arc::new(())
        }
        fn stage() -> DeviceServiceStage {
            DeviceServiceStage::Upstream
        }
    }

    impl DeviceService for Server {
        fn init(_: DeviceId) -> Self {
            Self
        }
        fn utilities(&self) -> ServerUtilitiesHandle {
            Arc::new(())
        }
    }

    /// An empty task to both threads, waited for.
    pub(super) fn nudge() {
        static BOTH: OnceLock<(DeviceHandle<Fusion>, DeviceHandle<Server>)> = OnceLock::new();
        let (fusion, server) = BOTH.get_or_init(|| {
            // The one CUDA device this crate hands out.
            let id = cubecl::cuda::CudaDevice::new(0).to_id();
            (DeviceHandle::new(id), DeviceHandle::new(id))
        });
        // A thread that is gone has nothing to be kept awake for.
        let _ = fusion.exclusive(|| ());
        let _ = server.exclusive(|| ());
    }
}
