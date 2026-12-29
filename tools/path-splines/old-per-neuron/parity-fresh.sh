#!/bin/bash
# parity-fresh.sh : the Rust comparison, on top of the main of the moment; when main moves while it waits, once more. Local merges only, nothing is pushed
S=/home/physics515/Projects/mummu-scratch-keep/scratch/spline-select W=/mnt/deepmem/Development/mummu-wt-spline-select
for i in $(seq 8); do
  git -C $W fetch -q origin main || exit 1
  if [ "$(git -C $W rev-list --count HEAD..origin/main)" != 0 ]; then
    [ -z "$(git -C $W status --porcelain --untracked-files=no)" ] || { echo "uncommitted changes, not merged"; exit 1; }
    git -C $W merge -q --no-edit -m "Merge remote-tracking branch 'origin/main' into claude/spline-select" -m "Co-Authored-By: Claude Code <noreply@anthropic.com>" origin/main || { git -C $W merge --abort; echo "main does not merge cleanly"; exit 1; }
  fi
  $S/bin/b build --release -p mummu-bench --example expert-pick --features mummu/cuda; r=$?; [ $r = 3 ] && continue; [ $r = 0 ] || exit $r
  cp /home/physics515/Projects/cargo-target-spline-select/release/examples/expert-pick $S/bin/expert-pick-card.new && touch $S/bin/expert-pick-card.new && mv $S/bin/expert-pick-card.new $S/bin/expert-pick-card
  bash $S/bin/card.sh parity $S/bin/parity.sh; r=$?; [ $r = 3 ] || exit $r; echo "main moved, again (try $i)"
done; exit 3
