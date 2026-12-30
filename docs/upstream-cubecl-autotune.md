# CubeCL autotune on a card that has never seen the model: answer first, race later

Mummu pins CubeCL `=0.11.0-pre.3` (workspace `Cargo.toml`). This file is a
ready-to-file upstream feature request, written 29 December 2026 from the
pinned sources and one measured first run. Nothing here has been filed yet;
delete this file (or mark it with the issue link) once it is. Before filing,
re-check it against the then-current CubeCL — a defer mode added upstream
needs no request — and fill in the card and driver of the measured run,
which the roadmap did not record.

## The measured cost

Kokoro's first sentence on a card with nothing known took 133 s in one rough
run (26 December 2026): 85 s compiling kernels that lose their race, 23 s the
needed ones, 21 s comparing them, 4 s loading and speaking. Answering with
default picks and racing later is expected to take about 27 s (an estimate:
the needed compiles plus loading and speaking). Default picks cost 22 to 29%
of speed until the race has run, which for a first answer is a good trade.

Mummu already answers first everywhere the choice is its own: an untuned
served model answers exact while its knob races wait for idle time, a saved
tune missing a race defers that race the same way, and Kokoro on the
processor runs on safe defaults while a background tune goes on. On the card
none of that helps, because the 85 s and the 21 s are CubeCL's autotune, not
Mummu's races: the first forward that meets an untuned key compiles and
benchmarks the candidates before it answers.

## Why no setting does it today (pinned 0.11.0-pre.3)

Verified in the pinned sources, 29 December 2026:

- `Tuner::check_tune` (`cubecl-runtime/src/tune/tuner.rs`) tunes inline on a
  cache miss: it marks the key pending and runs the adaptive schedule (or the
  fixed-sample pass) on the calling thread before returning a pick. The
  schedule's first pass gives every candidate a warmup and a sample, so every
  candidate is compiled before the operation answers
  (`cubecl-runtime/src/tune/schedule.rs`).
- `TuneCacheResult::Pending` exists, and a caller that sees it falls through
  to running the operation (`cubecl-runtime/src/tune/local.rs`, trying
  candidates in order) — but it is only returned when another thread is
  already tuning that key. There is no way to ask for that behaviour on a
  miss, and no way to mark a key pending and tune it later.
- `AutotuneConfig` (`cubecl-runtime/src/config/autotune.rs`) has no defer or
  off setting. `level` only anchors keys to size classes and, through
  burn-cubecl's bounds thresholds, sets how close to peak a candidate must
  land before the race short-circuits. `bench` only sets sample counts and
  elimination. `disable_cache` only turns off persistence.
- The short circuit can end a race before the remaining candidates are
  compiled, but only with a time limit from registered bounds, and Mummu
  cannot leave bounds on: computing them measures peak throughput, and the
  memory probe allocates its two buffers (up to 512 MiB each) in
  `build_kernel` before the cached throughput value is consulted
  (`cubecl-std/src/throughput/runners/memory_direct.rs`,
  `cubecl-std/src/throughput/base.rs`). On a card a model fills, that
  allocation fails on the device thread at every tune (20 such errors in one
  short Qwen4-35B run on 16 GB). So Mummu leaves the level at `Full` — no
  bounds, no short circuit, every candidate compiled — and pays the 85 s on
  a new card instead of device errors on a full one
  (`crates/mummu/src/backend.rs`, `configure_runtime`).

## The ask

**Title:** Autotune: execute the default candidate on a miss and tune in the
background (deferred autotune)

**Body:**

On a machine that has never run a model, the first execution of every
autotuned kernel compiles and benchmarks all candidates before answering. For
a speech model (Kokoro-82M) on a fresh card we measured a 133 s first
sentence, of which about 85 s was compiling candidates that lost and 21 s
comparing them; the kernels actually needed took 23 s. We would rather answer
at once with the default candidate — `TunableSet::fastest` already documents
index 0 as "a good default" — at a measured 22 to 29% speed cost, and race
later, when the application is idle.

Today there is no setting for that: `check_tune` tunes inline on a miss, and
`Pending` is only returned while another thread tunes the same key. Could
autotune gain a deferred mode, for example a config flag or a `TunableSet`
option under which a miss executes candidate 0, marks the key pending, and
tunes on a background thread (or when the application next calls in), caching
the pick when it lands? Callers that prefer today's behaviour keep it by
default.

A smaller change would already help: the memory-throughput probe allocates
its two buffers (up to 512 MiB each) in `build_kernel` before the cached
throughput value is consulted, so computing autotune bounds allocates about
1 GiB at every tune even when the value is cached. On a card a model fills,
that allocation fails on the device thread, which forces us to disable
bounds entirely (`AutotuneLevel::Full`) and lose the short circuit that
would otherwise stop a race before the remaining candidates compile. Not
allocating when the value is cached — or degrading to no bound when the
probe allocation fails — would let applications keep bounds on full cards.

## What Mummu does meanwhile

Compilation caching is on, so the cost is once per machine and driver, and
known tunes can carry compiled kernels made elsewhere (roadmap #264). The
remaining choices are upstream's defer mode, a patched copy of CubeCL (an
owner decision, not yet made), or shipping start-up files per card model
(also undecided). This request is the first of those.
