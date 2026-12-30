#!/usr/bin/env bash
set -euo pipefail
umask 077
export CUBLAS_WORKSPACE_CONFIG=:16:8 MALLOC_ARENA_MAX=2
cd "$(dirname "$0")/.."
work="${ISAAC_HOME:-$HOME/.local/share/snehil-isaac}/study-v1"
for seed in "$@"; do
  case "$seed" in
    401|409) task=recovery ;;
    419|421|431|433|439|443) task=recovery_eval ;;
    *) exit 2 ;;
  esac
  for i in {1..18}; do
    temp=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits)
    if ((temp<77)); then break; fi
    sleep 4
  done
  if ((temp>=83)); then echo "Pause until GPU cools"; exit 1; fi
  log="$work/recovery-$seed.log"
  systemd-run --user --scope -p MemoryHigh=1490M -p MemoryMax=1900M \
    bash scripts/trial.sh "$task" "$seed" >"$log" 2>&1 || { tail -28 "$log"; exit 1; }
  if grep -iE "invalid parameter|miss interactions|overflow|out of memory" "$log"; then exit 1; fi
  tail -6 "$log"
done
