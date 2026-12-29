#!/usr/bin/env bash
# The one gate harness, two jobs behind a single entry point:
#
#   tools/gates.sh hosted   CI legs that need no weights and no card: the
#                           committed-fixture parity checks, the load gate,
#                           and the budget harness's own label/room tests.
#                           This is the leg GitHub-hosted CI runs on every
#                           push and PR (.github/workflows/gates.yml).
#   tools/gates.sh full     hosted, then the real-weights legs in sequence:
#                           parity_gguf (OLMoE vs llama.cpp on the same file)
#                           and budget_moe (the perf suite's remaining gate,
#                           load + decode budgets from bench/BASELINE.md).
#                           Needs MUMMU_OLMOE_GGUF_PATH and MUMMU_LLAMA_SERVER
#                           naming real files, ~30 GB free COMMIT and ~28 GB
#                           of scratch beside the gguf. CI runs this only on
#                           a self-hosted runner (workflow_dispatch), because
#                           no hosted runner holds that build.
#   tools/gates.sh [--plain] [--require-fixtures] [--list]
#                           Every parity/budget gate on BOTH GPU feature
#                           sets — `fusion` on and off — from one invocation,
#                           so the second set cannot silently stop being
#                           exercised. This is the command the shared test
#                           run / release testing calls; before it existed
#                           the double-run was manual, happened once
#                           (2026-08-28), and the budget rows on the second
#                           set were never measured.
#
# Arms (everything else held equal, so a divergence is fusion's):
#   default    fusion + vulkan-spirv + cuda   (what consumers get)
#   no-fusion  vulkan-spirv + cuda            (--no-default-features)
#   plain      vulkan-spirv                   (only with --plain; the
#              2026-08-28 recorded column, and the no-CUDA build)
#
# Arms-mode gates are discovered, not listed:
# crates/mummu/tests/{parity_*,*_gate,intelligibility_*}.rs and
# crates/mummu-bench/tests/budget_*.rs, so a new gate joins both arms the
# day it lands instead of when someone remembers this file. The one
# exclusion is parity_qwen4exp_record: it is not a gate, it RECORDS the
# fixture the qwen4exp gate replays, and running it here (with
# --include-ignored) would rewrite the reference under the gate. (The
# hosted leg names it deliberately, without --ignored, to check the
# committed fixture stays self-consistent.)
#
# Skip rules differ by job, on purpose. In hosted/full, a gate that was
# ASKED to run and instead skipped is a FAILURE, not a pass: every
# real-weights gate is #[ignore]d and returns early with a "skipped:" line
# when its fixture env is absent, so a naive `cargo test -- --ignored` in
# CI exits 0 having measured nothing — the same false-green shape as the
# mislabeled f16 rows (bench/BASELINE.md). So `full` preflights its
# fixtures by name before cargo starts, and every leg's output is checked
# afterwards: a skip line, a FAILED result, or zero tests passed all fail
# the harness even when cargo itself exits 0 (a filter typo is the zero
# case). In arms mode, fixtures arrive by environment exactly as each gate
# documents (MUMMU_OLMOE_GGUF_PATH, MUMMU_LLAMA_SERVER, MUMMU_KOKORO_MOE,
# ...); a gate whose fixture is unset skips cleanly and says so, this
# script counts those lines per arm and prints them in the summary, and
# --require-fixtures turns any skip into a failure (release testing,
# where every fixture is supposed to be present).
#
# Legs/arms run one at a time, never in parallel: the budget leg is a
# timing measurement and must not share the machine with a parity load.
# Both arms always run, even if the first fails — a divergence report
# needs both numbers, and stopping at the first red arm is how the second
# set stays dark. Arms transcripts land in bench/gate-runs/ (gitignored
# scratch); the summary extracts the [parity...]/[budget...] lines so both
# sets' numbers can be pasted into bench/BASELINE.md side by side.
#
#   --list   (arms mode) print the gate list and the exact cargo
#            commands, run nothing.
#
# CARGO overrides the cargo binary (tools/gates-test.sh stubs it).

set -uo pipefail
here=$(cd "$(dirname "$0")/.." && pwd)
cd "$here" || exit 1
cargo=${CARGO:-cargo}
failures=0

# --- CI legs (hosted / full) -------------------------------------------

run_gate() { # label, then the cargo arguments
	local label=$1; shift
	local log status
	log=$(mktemp)
	echo "== gate: $label"
	echo "   $cargo $*"
	"$cargo" "$@" 2>&1 | tee "$log"
	status=${PIPESTATUS[0]}
	if [ "$status" -ne 0 ]; then
		echo "gate FAILED: $label (cargo exited $status)" >&2
		failures=$((failures + 1))
	elif grep -Eq 'skipped:|SKIPPED|leg skipped' "$log"; then
		echo "gate FAILED: $label skipped instead of running (see above); a requested gate that skips is not a pass" >&2
		failures=$((failures + 1))
	elif ! grep -Eq 'test result: ok\. [1-9][0-9]* passed' "$log"; then
		echo "gate FAILED: $label reported no passing test; nothing was measured" >&2
		failures=$((failures + 1))
	else
		echo "gate ok: $label"
	fi
	rm -f "$log"
}

hosted() {
	# Committed-fixture parity: the recorded Flash-Next reference must stay
	# self-consistent and the gate tighter than llama.cpp's own spread.
	# These run without the 111 GB shards (the shard legs stay ignored).
	run_gate "parity fixtures (qwen4exp)" \
		test --locked -p mummu --test parity_qwen4exp --test parity_qwen4exp_record
	run_gate "load gate" \
		test --locked -p mummu --test load_gate
	# The budget harness's own guards: the feature-set label a number wears
	# and the VRAM room decision. The budget measurement itself is `full`.
	run_gate "budget harness guards" \
		test --locked -p mummu-bench --lib
}

full() {
	local missing=0 var
	for var in MUMMU_OLMOE_GGUF_PATH MUMMU_LLAMA_SERVER; do
		if [ -z "${!var:-}" ]; then
			echo "full gates: $var is not set; the parity and budget legs cannot run, and skipping them is not a pass" >&2
			missing=1
		elif [ ! -f "${!var}" ]; then
			echo "full gates: $var is not a file: ${!var}" >&2
			missing=1
		fi
	done
	[ "$missing" -eq 0 ] || exit 2
	hosted
	run_gate "parity (OLMoE vs llama.cpp, same file)" \
		test --locked --release -p mummu --test parity_gguf -- --ignored --nocapture
	run_gate "budget (OLMoE load + decode, bench/BASELINE.md)" \
		test --locked --release -p mummu-bench --test budget_moe -- --ignored --nocapture
}

# --- Both feature sets (arms mode) --------------------------------------
# Globals run_arm reads; arms_mode fills them in.
gates=()
plain=0
require_fixtures=0
list_only=0
gate_out_base=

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
        echo "== [$arm] $cargo test -p $pkg --release $feature_args ${tests[*]} -- --include-ignored --nocapture --test-threads=1"
        if [ "$list_only" -eq 0 ]; then
            # shellcheck disable=SC2086 # feature_args is a deliberate word list
            "$cargo" test -p "$pkg" --release $feature_args "${tests[@]}" -- --include-ignored --nocapture --test-threads=1 2>&1 | tee -a "$log"
            local rc=${PIPESTATUS[0]}
            [ "$rc" -ne 0 ] && status=$rc
        fi
    done
    return "$status"
}

arms_mode() {
    plain=0
    require_fixtures=0
    list_only=0
    for arg in "$@"; do
        case "$arg" in
            --plain) plain=1 ;;
            --require-fixtures) require_fixtures=1 ;;
            --list) list_only=1 ;;
            *) echo "gates.sh: unknown argument: $arg" >&2; return 2 ;;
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
        return 2
    fi

    # Arm name -> cargo feature arguments. mummu-bench forwards the same three
    # features as mummu, so one argument list serves both packages.
    arms=("default:" "no-fusion:--no-default-features --features vulkan-spirv,cuda")
    [ "$plain" -eq 1 ] && arms+=("plain:--no-default-features --features vulkan-spirv")

    if [ "$list_only" -eq 1 ]; then
        echo "gates (${#gates[@]}): ${gates[*]}"
        for entry in "${arms[@]}"; do
            run_arm "${entry%%:*}" "${entry#*:}" /dev/null
        done
        return 0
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
    return "$overall"
}

mode=${1:-}
case "$mode" in
	hosted|full)
		if [ "$#" -ne 1 ]; then
			echo "usage: tools/gates.sh [hosted|full|--plain|--require-fixtures|--list]" >&2
			exit 2
		fi
		"$mode"
		;;
	""|--plain|--require-fixtures|--list)
		arms_mode "$@"
		exit $?
		;;
	*)
		echo "usage: tools/gates.sh [hosted|full|--plain|--require-fixtures|--list]" >&2
		exit 2
		;;
esac

if [ "$failures" -ne 0 ]; then
	echo "gates: $failures leg(s) failed" >&2
	exit 1
fi
echo "gates: all $mode legs passed"
