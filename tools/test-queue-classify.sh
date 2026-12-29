#!/usr/bin/env bash
# Which queue a test run belongs in: the card's, or the processor's.
#
# Usage:
#   tools/test-queue-classify.sh cargo test -p mummu --release -- --skip gpu
#   tools/test-queue-classify.sh --self-test
#
# Prints "card" or "processor". The nightly test queue files a run by this
# match instead of by substring: a filter naming the card tests (they carry
# "gpu" in their names and are #[ignore]d until run on purpose) is a card
# job, but a --skip naming them is the opposite -- a processor-only run
# that must not wait for the card. The old substring match filed
# `-- --skip gpu` as a card job; here a --skip value never counts, in
# either spelling (`--skip gpu`, `--skip=gpu`), however many there are.
# A positive gpu filter still wins over a skip of some other gpu test:
# that run does touch the card.
set -euo pipefail

classify() {
    local card=0 prev=""
    local tok
    for tok in "$@"; do
        if [ "$prev" = "--skip" ]; then
            prev=""
            continue
        fi
        case "$tok" in
            --skip) prev="--skip" ;;
            --skip=*) ;;
            *gpu*) card=1 ;;
        esac
    done
    if [ "$card" = 1 ]; then
        echo card
    else
        echo processor
    fi
}

self_test() {
    local failures=0
    check() {
        local want="$1"
        shift
        local got
        got="$(classify "$@")"
        if [ "$got" != "$want" ]; then
            echo "FAIL: want $want, got $got: $*" >&2
            failures=$((failures + 1))
        fi
    }
    # The fault this fixes: skipping the card tests is processor-only.
    check processor cargo test -p mummu --release -- --skip gpu
    check processor cargo test -p mummu -- --skip=gpu
    check processor cargo test -- --skip gpu --skip real_
    check processor cargo test kquant -- --skip gpu
    # Naming the card tests, in either filter position, is a card job.
    check card cargo test -p mummu gpu -- --ignored
    check card cargo test -- --ignored gpu_kquant
    check card cargo test -- --exact nn::kquant_gpu::tests::gpu_gemv3_matches_single_gemvs
    # A positive gpu filter wins over skipping a different gpu test.
    check card cargo test gpu -- --ignored --skip gpu_races
    # No gpu anywhere: processor, as before.
    check processor cargo test -p mummu --release
    check processor cargo test -p mummu flex -- --test-threads=4
    if [ "$failures" != 0 ]; then
        echo "$failures classification(s) wrong" >&2
        return 1
    fi
    echo "all classifications right"
}

if [ "${1:-}" = "--self-test" ]; then
    self_test
elif [ "$#" = 0 ]; then
    echo "usage: $0 <test command...> | --self-test" >&2
    exit 2
else
    classify "$@"
fi
