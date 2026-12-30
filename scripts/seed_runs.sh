#!/usr/bin/env bash
# Run one GPU job at a time. Resume only a complete, matching experiment.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
base="${ISAAC_HOME:-$HOME/.local/share/snehil-isaac}"
work="$base/study-v1"
mkdir -p "$work"
variant="${1:?baseline or efficient}"
shift
case "$variant" in baseline|efficient) ;; *) exit 2 ;; esac
for seed in "$@"; do
    case "$seed" in 11|19|23) ;; *) exit 2 ;; esac
    tag="$variant-$seed"
    if [[ -s "$work/$tag.path" && -s "$(cat "$work/$tag.path")/model_100.pt" ]]; then
        echo "Already trained $tag"; continue
    fi
    echo "Training $tag"
    log="$work/$tag.log"
    systemd-run --user --scope -p MemoryHigh=1150M -p MemoryMax=1750M \
      bash scripts/trial.sh train "$variant" "$seed" 32 100 >"$log" 2>&1 || { tail -22 "$log"; exit 1; }
    dir=$(sed -n 's/^Completed training in //p' "$log" | tail -1)
    test -s "$dir/model_100.pt" && test -s "$dir/training.json" || exit 1
    printf '%s\n' "$dir" >"$work/$tag.path"
    cat "$dir/training.json"
    sync "$work/$tag.path"
done
