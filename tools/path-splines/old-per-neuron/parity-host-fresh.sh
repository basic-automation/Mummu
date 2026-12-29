#!/bin/bash
# parity-host-fresh.sh : the Rust comparison, on top of the main of the moment; when main moves while it waits, once more. Local merges only, nothing is pushed
S=/home/physics515/Projects/mummu-scratch-keep/scratch/spline-select W=/mnt/deepmem/Development/mummu-wt-spline-select
for i in $(seq 8); do
  git -C $W fetch -q origin main || exit 1
  if [ "$(git -C $W rev-list --count HEAD..origin/main)" != 0 ]; then
    [ -z "$(git -C $W status --porcelain --untracked-files=no)" ] || { echo "uncommitted changes, not merged"; exit 1; }
    git -C $W merge -q --no-edit -m "Merge remote-tracking branch 'origin/main' into claude/spline-select" -m "Co-Authored-By: Claude Code <noreply@anthropic.com>" origin/main || { git -C $W merge --abort; echo "main does not merge cleanly"; exit 1; }
  fi
  $S/bin/b build --release -p mummu-bench --example expert-pick; r=$?; [ $r = 3 ] && continue; [ $r = 0 ] || exit $r
  bash $S/bin/card.sh parity-host $S/bin/parity-host.sh; r=$?; [ $r = 3 ] || exit $r; echo "main moved, again (try $i)"
done; exit 3
