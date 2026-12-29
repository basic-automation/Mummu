#!/usr/bin/env bash
# Size tonight's review of main (docs/nightly-review.md): the range since
# the last reviewed commit, and how the changed files fall across the five
# reader partitions, so the night is planned before it starts.
#
# Usage: tools/nightly-review.sh [head]     (default origin/main)
#        tools/nightly-review.sh --check   (marker sanity only, for gates)
#
# The marker is docs/reviews/last-reviewed: one full hash. A missing or
# unresolvable marker is an error, never a silent review of everything —
# a range nobody chose is how a night gets spent re-reading old code while
# the new merges go unread.

set -u
cd "$(git rev-parse --show-toplevel)" || exit 1

marker_file=docs/reviews/last-reviewed
if [ ! -f "$marker_file" ]; then
    echo "nightly-review: $marker_file missing; record the last reviewed commit first" >&2
    exit 1
fi
marker=$(tr -d '[:space:]' < "$marker_file")
if ! git cat-file -e "$marker^{commit}" 2>/dev/null; then
    echo "nightly-review: marker '$marker' is not a commit in this clone (fetch first?)" >&2
    exit 1
fi
if [ "${1:-}" = "--check" ]; then
    echo "nightly-review: marker $marker resolves"
    exit 0
fi

head=${1:-origin/main}
if ! git cat-file -e "$head^{commit}" 2>/dev/null; then
    echo "nightly-review: head '$head' is not a commit in this clone (fetch first?)" >&2
    exit 1
fi
head_hash=$(git rev-parse "$head")

if ! git merge-base --is-ancestor "$marker" "$head_hash"; then
    echo "nightly-review: marker $marker is not an ancestor of $head; the range would not be 'since the last review'" >&2
    exit 1
fi

echo "range: $marker..$head_hash"
echo "commits: $(git rev-list --count "$marker..$head_hash")"
git diff --shortstat "$marker..$head_hash" | sed 's/^/diff:/'

# The five partitions of docs/nightly-review.md, in reader order. A file
# counts once, in the first partition that claims it; reader 5 takes the
# rest. Keep these patterns in step with the doc.
git diff --name-only "$marker..$head_hash" | awk '
    /^crates\/mummu\/src\/onboard\//                                  { n[1]++; next }
    /^crates\/mummu\/src\/(nn|flex)\//                                { n[2]++; next }
    /^crates\/mummu\/src\/(models|audio|convert)\//                    { n[3]++; next }
    /^crates\/mummu\/src\/(vision|eval)\.rs$/                         { n[3]++; next }
    /^crates\/mummu-(serve|app)\//                                    { n[4]++; next }
    /^crates\/mummu\/src\/[^\/]+$/                                    { n[4]++; next }
    /^crates\/mummu\/src\//                                           { n[4]++; next }
                                                                      { n[5]++ }
    END {
        split("onboard|nn+flex|models/audio/convert|serve/app/top-level|small crates/tools/docs/tests", label, "|")
        for (i = 1; i <= 5; i++) printf "reader %d (%s): %d files\n", i, label[i], n[i]
    }'
echo "pin the head ($head_hash) for the whole review; commits after it are next night's."
