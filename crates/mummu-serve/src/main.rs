//! The `mummu-serve` binary: read the environment, hand it to the library.
//!
//! Everything that used to live here is now `mummu_serve` the library (see
//! `lib.rs`) so the Tauri desktop shell can run the same routers in-process.
//! This file is only the env-to-argument translation and the process exit
//! code, and it is deliberately the *only* place that reads `MUMMU_ADDR` /
//! `MUMMU_OLLAMA_ADDR` — a library that reached for the environment behind
//! its caller's back would give the app a second, invisible config surface.
//!
//! Configuration (env): `MUMMU_ADDR` (default `0.0.0.0:8095`),
//! `MUMMU_OLLAMA_ADDR` (default `0.0.0.0:11435`; `off` disables the
//! ollama shim only — the OpenAI `/v1/...` routes stay on `MUMMU_ADDR`),
//! `MUMMU_OPENAI` (`off` removes `/v1/...` from both listeners, leaving
//! the native API and the shim up — each surface switches off alone),
//! `MUMMU_MODELS_DIR` (default `./models`).
//!
//! # The supervisor
//!
//! After a card fault the server exits with code 75 so that something
//! restarts it into a clean process (see `recovery`). Under Docker's
//! `restart: unless-stopped` or a service manager that something exists;
//! under a plain start nothing did, and every request failed from then on.
//! So the binary supervises itself: started plainly, it re-runs itself as a
//! child (marked with [`CHILD_ARG`]) and starts a fresh child whenever one
//! exits asking for a restart. Any other exit — clean, failure, a signal —
//! is the supervisor's exit too, unchanged, so an external supervisor still
//! sees exactly what it saw before and can apply its own policy on top.
//! `deploy/mummu-serve.service` is the same arrangement for systemd.

#![warn(clippy::pedantic, clippy::nursery, clippy::all)]
// Whether a loaded model may go to another thread is asked through all of its
// types, down to the backend's: as deep as mummu itself needs.
#![recursion_limit = "512"]

use std::process::{Child, Command, ExitCode, ExitStatus};
use std::time::{Duration, Instant};

/// Marks the supervised child. Not a user switch: the supervisor adds it,
/// the child strips it, and passing it by hand only opts out of supervision.
const CHILD_ARG: &str = "--mummu-supervised-child";

/// A child that asks for a restart this soon after starting, this many
/// times in a row, is not being cured by restarting — the supervisor gives
/// up and exits with the child's code, leaving the failure visible (and an
/// external supervisor free to act) instead of spinning. `recovery` already
/// budgets one restart per thirty minutes, so reaching this means something
/// outside that budget is exiting 75.
const RAPID_RESTART: Duration = Duration::from_secs(30);
const RAPID_RESTART_LIMIT: u32 = 3;
/// Breathing room before the fresh child binds the ports the old one held.
const RESTART_DELAY: Duration = Duration::from_secs(1);

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == CHILD_ARG) {
        let runtime = tokio::runtime::Builder::new_multi_thread().enable_all().build().expect("tokio runtime");
        runtime.block_on(serve())
    } else {
        supervise(&args)
    }
}

/// What the supervisor does with one child's exit.
#[derive(Debug, PartialEq, Eq)]
enum Next {
    /// Start a fresh child; carries the new rapid-restart count.
    Restart(u32),
    /// Exit with this code.
    Exit(u8),
}

fn next(status: ExitStatus, ran_for: Duration, rapid: u32) -> Next {
    match status.code() {
        Some(code) if code == mummu_serve::recovery::EXIT_RESTART => {
            let rapid = if ran_for < RAPID_RESTART { rapid + 1 } else { 0 };
            if rapid >= RAPID_RESTART_LIMIT {
                Next::Exit(u8::try_from(code).unwrap_or(1))
            } else {
                Next::Restart(rapid)
            }
        }
        Some(code) => Next::Exit(u8::try_from(code).unwrap_or(1)),
        // Killed by a signal: no code to pass on, and restarting over an
        // operator's kill would fight them. Failure, plainly.
        None => Next::Exit(1),
    }
}

fn supervise(args: &[String]) -> ExitCode {
    let exe = match std::env::current_exe() {
        Ok(exe) => exe,
        Err(e) => {
            eprintln!("[mummu-serve] cannot find own executable to supervise ({e}); serving unsupervised");
            let runtime = tokio::runtime::Builder::new_multi_thread().enable_all().build().expect("tokio runtime");
            return runtime.block_on(serve());
        }
    };
    install_signal_forwarding();
    let mut rapid = 0;
    loop {
        let started = Instant::now();
        let mut child = match Command::new(&exe).args(args).arg(CHILD_ARG).spawn() {
            Ok(child) => child,
            Err(e) => {
                eprintln!("[mummu-serve] cannot start supervised child ({e})");
                return ExitCode::FAILURE;
            }
        };
        let status = wait(&mut child);
        match next(status, started.elapsed(), rapid) {
            Next::Restart(count) => {
                rapid = count;
                eprintln!("[mummu-serve] server exited asking for a restart; starting a clean process");
                std::thread::sleep(RESTART_DELAY);
            }
            Next::Exit(code) => return ExitCode::from(code),
        }
    }
}

/// Wait for the child, forwarding a stop signal aimed at the supervisor
/// (Docker and systemd signal the main process, not the group) so the child
/// shuts down instead of being orphaned with the ports.
fn wait(child: &mut Child) -> ExitStatus {
    loop {
        match child.try_wait() {
            Ok(Some(status)) => return status,
            Ok(None) => {}
            Err(e) => {
                eprintln!("[mummu-serve] waiting on supervised child failed ({e})");
                let _ = child.kill();
                return child.wait().expect("child reaped after kill");
            }
        }
        forward_pending_signal(child);
        std::thread::sleep(Duration::from_millis(100));
    }
}

#[cfg(unix)]
static PENDING_SIGNAL: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);

#[cfg(unix)]
extern "C" fn note_signal(signal: i32) {
    PENDING_SIGNAL.store(signal, std::sync::atomic::Ordering::SeqCst);
}

#[cfg(unix)]
fn install_signal_forwarding() {
    // SAFETY: plain signal(2) registrations; the handler only stores the
    // signal number for the wait loop to forward.
    unsafe {
        libc::signal(libc::SIGINT, note_signal as usize);
        libc::signal(libc::SIGTERM, note_signal as usize);
    }
}

#[cfg(not(unix))]
fn install_signal_forwarding() {}

#[cfg(unix)]
fn forward_pending_signal(child: &Child) {
    let signal = PENDING_SIGNAL.swap(0, std::sync::atomic::Ordering::SeqCst);
    if signal != 0 {
        // SAFETY: kill(2) on our own child's pid.
        unsafe {
            libc::kill(i32::try_from(child.id()).unwrap_or(-1), signal);
        }
    }
}

#[cfg(not(unix))]
fn forward_pending_signal(_child: &Child) {}

async fn serve() -> ExitCode {
    // FIRST, before anything in this process prints a byte. Everything written
    // before the tee is installed reaches only `docker logs` — and the very
    // first lines (the rayon warning below, the adapter inventory, the device
    // policy) are the ones an operator asking "is it doing anything?" wants.
    // `serve_on` installs it too, for the desktop shell that never runs main;
    // it is idempotent, so the second call is free.
    mummu_serve::logs::install();

    // Raise the Windows system timer to 1 ms for this process. This was
    // theory six of the ~28 ms/layer readback stall (two default quanta,
    // 2 x 15.625 ms — a suspicious fit) and it measurably changed NOTHING:
    // the stall turned out to be the GPU fence surfacing at the first CPU
    // touch of wgpu's deferred-mapped readback bytes (see mapped-wait-probe
    // and the drain in nn/moe.rs). Kept anyway: any real timed park in the
    // wgpu poll path rounds to 1 ms instead of 15.6 ms under it, and the
    // only cost is slightly higher idle power.
    #[cfg(windows)]
    {
        #[link(name = "winmm.dll", kind = "raw-dylib", modifiers = "+verbatim")]
        unsafe extern "system" {
            fn timeBeginPeriod(u_period: u32) -> u32;
        }
        // SAFETY: plain WinMM call, documented to accept 1; the matching
        // timeEndPeriod is deliberately skipped — the raised resolution
        // should last exactly as long as the process.
        unsafe {
            timeBeginPeriod(1);
        }
    }

    // Before flex ever touches the global rayon pool: the compute herd runs
    // below every service thread, and on Linux only on idle cycles (see
    // `sysmon::install_compute_pool`).
    mummu_serve::sysmon::install_compute_pool();

    let addr = std::env::var("MUMMU_ADDR").unwrap_or_else(|_| mummu_serve::DEFAULT_ADDR.into());
    let shim_addr = std::env::var("MUMMU_OLLAMA_ADDR").unwrap_or_else(|_| mummu_serve::DEFAULT_OLLAMA_ADDR.into());
    let openai = !mummu_serve::openai_disabled(&std::env::var("MUMMU_OPENAI").unwrap_or_else(|_| "on".into()));

    let root = mummu_serve::prepare_models_root().expect("models dir must be creatable");
    // This binary runs under a supervisor — its own, above, and in production
    // Docker's `restart: unless-stopped` on top — so a GPU backend that a
    // reload cannot cure may be cured by exiting and letting it start a clean
    // process. The library never decides that on its own: the desktop shell
    // runs the same routers in-process, where an exit would close the window.
    // Also replays the log lines a previous process left behind when it did
    // exactly that. See `recovery`.
    mummu_serve::recovery::supervised(&root);
    mummu_serve::log_device_policy(&root);

    match mummu_serve::serve_with(&addr, Some(&shim_addr), openai).await {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("[mummu-serve] {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn status(code: i32) -> ExitStatus {
        // A real status with the wanted code, from a shell that exits with it.
        #[cfg(unix)]
        let mut cmd = {
            let mut c = Command::new("sh");
            c.arg("-c").arg(format!("exit {code}"));
            c
        };
        #[cfg(not(unix))]
        let mut cmd = {
            let mut c = Command::new("cmd");
            c.arg("/C").arg(format!("exit {code}"));
            c
        };
        cmd.status().expect("shell exits")
    }

    #[test]
    fn only_a_restart_exit_restarts() {
        let restart = mummu_serve::recovery::EXIT_RESTART;
        assert_eq!(next(status(restart), Duration::from_secs(3600), 0), Next::Restart(0));
        assert_eq!(next(status(0), Duration::from_secs(3600), 0), Next::Exit(0));
        assert_eq!(next(status(1), Duration::from_secs(3600), 0), Next::Exit(1));
    }

    #[test]
    fn rapid_restarts_give_up_and_a_long_run_resets_the_count() {
        let restart = mummu_serve::recovery::EXIT_RESTART;
        assert_eq!(next(status(restart), Duration::from_secs(5), 0), Next::Restart(1));
        assert_eq!(next(status(restart), Duration::from_secs(5), 1), Next::Restart(2));
        assert_eq!(next(status(restart), Duration::from_secs(5), 2), Next::Exit(75));
        assert_eq!(next(status(restart), RAPID_RESTART, 2), Next::Restart(0));
    }
}
