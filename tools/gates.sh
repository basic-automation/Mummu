#!/usr/bin/env bash
# Run every parity/budget gate on BOTH GPU feature sets — `fusion` on and
# off — from one invocation, so the second set cannot silently stop being
# exercised (ROADMAP: "Run every gate on BOTH feature sets"). This is the
# command the shared test run / release testing calls; before it existed the
# double-run was manual, happened once (2026-08-28), and the budget rows on
# the second set were never measured.
#
# Arms (everything else held equal, so a divergence is fusion's):
#   default    fusion + vulkan-spirv + cuda   (what consumers get)
#   no-fusion  vulkan-spirv + cuda            (--no-default-features)
#   plain      vulkan-spirv                   (only with --plain; the
#              2026-08-28 recorded column, and the no-CUDA build)
#
# Gates are discovered, not listed: crates/mummu/tests/{parity_*,*_gate,
# intelligibility_*}.rs and crates/mummu-bench/tests/budget_*.rs, so a new
# gate joins both arms the day it lands instead of when someone remembers
# this file. The one exclusion is parity_qwen4exp_record: it is not a gate,
# it RECORDS the fixture the qwen4exp gate replays, and running it here
# would rewrite the reference under the gate.
#
# Fixtures arrive by environment exactly as each gate documents
# (MUMMU_OLMOE_GGUF_PATH, MUMMU_LLAMA_SERVER, MUMMU_KOKORO_MOE, ...). A gate
# whose fixture is unset skips cleanly and says so; this script counts those
# lines per arm and prints them in the summary, because a skip that reads
# as a pass is the failure mode the VRAM precondition work removed.
# --require-fixtures turns any skip into a failure (release testing, where
# every fixture is supposed to be present).
#
# Both arms always run, even if the first fails — a divergence report needs
# both numbers, and stopping at the first red arm is how the second set
# stays dark. Exit is nonzero if any arm failed (or skipped, under
# --require-fixtures). Transcripts land in bench/gate-runs/ (gitignored
# scratch); the summary extracts the [parity...]/[budget...] lines so both
# sets' numbers can be pasted into bench/BASELINE.md side by side.
#
# Usage: tools/gates.sh [--plain] [--require-fixtures] [--list]
#   --list   print the gate list and the exact cargo commands, run nothing.

set -u
cd "$(dirname "$0")/.." || exit 2

plain=0
require_fixtures=0
list_only=0
for arg in "$@"; do
    case "$arg" in
        --plain) plain=1 ;;
        --require-fixtures) require_fixtures=1 ;;
        --list) list_only=1 ;;
        *) echo "gates.sh: unknown argument: $arg" >&2; exit 2 ;;
    esac
done

# Discover gates as "package:test-binary" pairs.
gates=()
for f in crates/mummu/tests/parity_*.rs crates/mummu/tests/*_gate.rs crates/mummu/tests/intelligibility_*.rs; do
    [ -e "$f" ] || continue
    name=$(basename "$f" .rs)
    [ "$name" = "parity_qwen4exp_record" ] && continue
    gates+=("mummu:$name")
done
for f in crates/mummu-bench/tests/budget_*.rs; do
    [ -e "$f" ] || continue
    gates+=("mummu-bench:$(basename "$f" .rs)")
done
# A gate file matching two patterns (parity_*_gate) must not run twice.
IFS=$'\n' gates=($(printf '%s\n' "${gates[@]}" | sort -u)); unset IFS
if [ "${#gates[@]}" -eq 0 ]; then
    echo "gates.sh: no gates discovered — the patterns no longer match the tree" >&2
    exit 2
fi

# Arm name -> cargo feature arguments. mummu-bench forwards the same three
# features as mummu, so one argument list serves both packages.
arms=("default:" "no-fusion:--no-default-features --features vulkan-spirv,cuda")
[ "$plain" -eq 1 ] && arms+=("plain:--no-default-features --features vulkan-spirv")

run_arm() {
    local arm=$1 feature_args=$2 log=$3
    local status=0
    # real_keep_all_gate writes logits to $MUMMU_GATE_OUT; give each arm its
    # own directory so the second arm cannot overwrite (or, with
    # MUMMU_GATE_REF pointing at the same place, "verify" against) the first.
    if [ -n "${gate_out_base:-}" ]; then
        MUMMU_GATE_OUT="$gate_out_base-$arm"
        export MUMMU_GATE_OUT
    fi
    # Group gates by package: one cargo invocation per package per arm, so
    # the feature set is compiled once and every gate binary in it runs.
    local pkg
    for pkg in mummu mummu-bench; do
        local tests=()
        local g
        for g in "${gates[@]}"; do
            [ "${g%%:*}" = "$pkg" ] && tests+=(--test "${g#*:}")
        done
        [ "${#tests[@]}" -eq 0 ] && continue
        # One test at a time: gates share the card and fixture servers, and
        # a budget number taken beside another gate is not a budget number.
        echo "== [$arm] cargo test -p $pkg --release $feature_args ${tests[*]} -- --include-ignored --nocapture --test-threads=1"
        if [ "$list_only" -eq 0 ]; then
            # shellcheck disable=SC2086 # feature_args is a deliberate word list
            cargo test -p "$pkg" --release $feature_args "${tests[@]}" -- --include-ignored --nocapture --test-threads=1 2>&1 | tee -a "$log"
            local rc=${PIPESTATUS[0]}
            [ "$rc" -ne 0 ] && status=$rc
        fi
    done
    return "$status"
}

if [ "$list_only" -eq 1 ]; then
    echo "gates (${#gates[@]}): ${gates[*]}"
    for entry in "${arms[@]}"; do
        run_arm "${entry%%:*}" "${entry#*:}" /dev/null
    done
    exit 0
fi

mkdir -p bench/gate-runs
gate_out_base=${MUMMU_GATE_OUT:-}
stamp=$(date +%Y-%m-%d-%H%M%S)
overall=0
summary=()
for entry in "${arms[@]}"; do
    arm=${entry%%:*}
    log="bench/gate-runs/$stamp-$arm.log"
    : > "$log"
    echo "== arm: $arm (transcript: $log)"
    if run_arm "$arm" "${entry#*:}" "$log"; then
        result=PASS
    else
        result=FAIL
        overall=1
    fi
    skips=$(grep -ciE 'skipped:|SKIPPED, not a regression' "$log" || true)
    if [ "$skips" -gt 0 ]; then
        result="$result, $skips skip line(s) — those gates did not run"
        [ "$require_fixtures" -eq 1 ] && overall=1
    fi
    summary+=("[$arm] $result")
    # The numbers, beside the set that produced them, for BASELINE.md.
    grep -E '^\[(parity|budget)' "$log" | sed "s/^/[$arm] /" || true
done

echo "== gates summary"
printf '%s\n' "${summary[@]}"
exit "$overall"
