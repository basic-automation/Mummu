#!/usr/bin/env bash
# The card suites, in one place, so none is left to memory.
#
# The shared run itself (the queue that gives one job the card at a time)
# lives outside this repo; this script is the manifest it should call, and
# the check that keeps the manifest complete. A suite belongs here when its
# tests need the card: an #[ignore] reason naming a CUDA card / a real GPU,
# or a body that takes gpu_device(). Changes to exchanges, routing or
# recordings need every suite here, always — those are the changes whose
# failures only show on the card (real_capture_threads, real_split_blocks
# and real_placement were each skipped before a merge at times).
#
#   tools/card-suites.sh           print the suites, one cargo command each
#   tools/card-suites.sh --check   fail if a card suite in the tree is
#                                  missing from the list below
#   tools/card-suites.sh --run     run them in order, stop at first failure
set -euo pipefail
cd "$(dirname "$0")/.."

# Library kernel tests: every gpu_-named test in the crate, ignored or not.
lib='cargo test -p mummu --release --lib -- --ignored gpu_ --nocapture'

# Integration suites that need the card. Keep alphabetical; --check enforces
# that this list covers every card suite the tree contains.
suites=(
  parity_kokoro
  real_autotune_cache
  real_capture_session
  real_capture_threads
  real_placement
  real_split_blocks
)

case "${1:---list}" in
  --list)
    echo "$lib"
    for s in "${suites[@]}"; do
      echo "cargo test -p mummu --release --test $s -- --ignored --nocapture"
    done
    ;;
  --check)
    missing=0
    for f in crates/*/tests/*.rs; do
      # A card suite: an ignore reason naming the card, or a gpu_device()
      # body. Files that merely mention CUDA in prose do not count.
      if grep -qE '#\[ignore = "[^"]*(CUDA card|real GPU)' "$f" ||
         grep -q 'gpu_device()' "$f"; then
        name="$(basename "$f" .rs)"
        found=0
        for s in "${suites[@]}"; do [ "$s" = "$name" ] && found=1; done
        if [ "$found" = 0 ]; then
          echo "card suite missing from tools/card-suites.sh: $name ($f)" >&2
          missing=1
        fi
      fi
    done
    [ "$missing" = 0 ] && echo "every card suite in the tree is listed"
    exit "$missing"
    ;;
  --run)
    eval "$lib"
    for s in "${suites[@]}"; do
      cargo test -p mummu --release --test "$s" -- --ignored --nocapture
    done
    ;;
  *)
    echo "usage: $0 [--list|--check|--run]" >&2
    exit 2
    ;;
esac
