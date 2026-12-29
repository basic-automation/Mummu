# The nightly review of main

Since 23 December 2026 branches merge on the shared run, and main is reviewed
once a night instead of every branch being re-checked before merge. This file
is the standing shape of that review, so restarting it after a pause is a
matter of running it, not reinventing it. The review of 24 to 25 December
(08bd196 to 0eab5c8) is the model: five readers, 13 findings, all 13 held
after a second pass tried to disprove each one.

## The range

One review reads everything merged since the last one. The last reviewed
commit is recorded in `docs/reviews/last-reviewed` (one full hash, nothing
else). `tools/nightly-review.sh` prints the range from that marker to a head
(default `origin/main`), the commit and file counts, and the five partitions
below with their changed-file counts, so a night's work is sized before it
starts. Pin the head at the start: main moves while the review runs, and
commits after the pin belong to the next night, named as such in the record.

## The five readers

Each reader owns one partition and reads the diff in it, plus whatever the
diff touches outside it. Partitions follow where defects live, not crate
boundaries alone:

1. `crates/mummu/src/onboard/**` — loader, placement, weights, arch facts.
2. `crates/mummu/src/nn/**` and `crates/mummu/src/flex/**` — kernels,
   attention, routing, race verdicts.
3. `crates/mummu/src/models/**`, `audio/**`, `vision.rs`, `convert/**` —
   model families and their front ends.
4. `crates/mummu-serve/**`, `crates/mummu-app/**`, and the top-level
   `crates/mummu/src` modules the others do not own — sampling, grammar,
   retrieval, tuning, the served surface.
5. Everything else: the small crates (`mummu-mix`, `mummu-schedule`,
   `mummu-num`, `mummu-bench`, `mummu-testkit`), `tools/**`, `docs/**`,
   manifests, workflows, and the integrity of tests and examples (a test
   that asserts nothing and a gate that skips silently are findings).

Readers look for real defects only: wrong answers, panics on plausible
inputs, memory accounting errors, cache or key collisions, locks held across
the thread pool, silent fallbacks that change semantics, and roadmap boxes
ticked for work the code does not do. Style is not a finding. Every finding
carries a severity, the file and line at the pinned head, a concrete failure
scenario, the evidence in the code, and how to settle it (a test, a
measurement, a comparison). A partition with no findings says so plainly and
lists what was checked; invented findings cost the disprover's night.

## The disprover

A second pass — not one of the five readers — tries to disprove every
finding against the code at the pinned head: is the scenario reachable, does
a guard elsewhere already cover it, does the cited line say what the reader
claims? Each finding ends held, refuted (with the covering code named), or
downgraded. Only held findings go on the follow-up list; refuted ones stay
in the night's record so the same doubt is not re-raised next week.

## Where findings go

The follow-up list is the place for everything found after a merge: its open
lines are carried into `ROADMAP.md`, sorted by subject. A held finding
becomes an open roadmap line saying what, where it came from (the review
date and range), and how to settle it. The night's own record — range,
readers, findings held and refuted, areas checked clean — lands in
`docs/reviews/<date>.md`, and `docs/reviews/last-reviewed` moves to the
pinned head in the same change. A review that does not move the marker did
not happen, as far as the next night is concerned.

## What a review is not

It does not fix what it finds (fixes are their own changes, test-first where
the finding is a wrong answer), it does not re-time performance (suspected
slowdowns go on the follow-up list), and it does not substitute for the
shared run or for release testing. Inspection only: a finding that needs a
card, a model file, or a phone to settle says so, and that settling is
scheduled work, not review work.
