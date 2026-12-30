#!/usr/bin/env bash
# Local NVIDIA Preview 4 runtime, isolated from the ROS and Windows environments.
set -eo pipefail
umask 077
ulimit -c 0
cd "$(dirname "$0")/.."
base="${ISAAC_HOME:-$HOME/.local/share/snehil-isaac}"
export PATH="$base/venv/bin:$PATH"
export PYTHONPATH="$base/isaacgym/python:$base/rsl_rl-1.0.2"
export LD_LIBRARY_PATH="$base/python/cpython-3.8.20-linux-x86_64-gnu/lib:/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"
export TORCH_EXTENSIONS_DIR="$base/extensions"
export CUDA_MODULE_LOADING=LAZY
export ISAAC_HEADLESS_MODEL="$base/headless-$$.urdf"
export PYTHONFAULTHANDLER=1
export ISAAC_LOG_ROOT="$base/runs"
export MPLCONFIGDIR="$base/mpl"
export MAX_JOBS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
mkdir -p "$ISAAC_LOG_ROOT"
py="$base/venv/bin/python"
args=(--task anymal_c_rough --headless --sim_device cuda:0 --pipeline gpu --rl_device cuda:0)
if [ "${ISAAC_CPU_PHYSICS:-0}" = 1 ]; then
  args=(--task anymal_c_rough --headless --sim_device cpu --pipeline cpu --rl_device cuda:0)
fi
case "$1" in
  fit_slope|slope_eval|recovery|recovery_eval|live_scene)
    "$py" -u "scripts/$1.py" "${args[@]}" --seed "$2"
    ;;
  fit_routes)
    "$py" -u scripts/fit_routes.py "${args[@]}" --seed 239
    ;;
  route)
    "$py" -u scripts/route_eval.py "${args[@]}" --seed "$2"
    ;;
  fit_footholds)
    "$py" -u scripts/fit_footholds.py "${args[@]}" --seed 181
    ;;
  foothold)
    "$py" -u scripts/foothold_eval.py "${args[@]}" --seed "$2"
    ;;
  distance_eval)
    "$py" -u scripts/distance_eval.py "${args[@]}" --seed "$2"
    ;;
  distance)
    "$py" -u scripts/distance_train.py "${args[@]}" --seed "${2:-127}"
    ;;
  benchmark)
    "$py" -u scripts/paired_eval.py "${args[@]}" --seed "${2:-103}"
    ;;
  check)
    "$py" -c 'from isaacgym import gymapi,gymtorch; import torch; from rsl_rl.runners import OnPolicyRunner; print(torch.__version__,torch.cuda.get_device_name(),torch.cuda.mem_get_info())'
    "$py" scripts/check_ablations.py
    ;;
  train)
    VARIANT="${2:-baseline}" "$py" -u scripts/ablations.py "${args[@]}" --seed "${3:-11}" --num_envs "${4:-4}" --max_iterations "${5:-2}"
    ;;
  eval)
    CHECKPOINT="$2" "$py" -u scripts/heldout.py "${args[@]}" --seed "${3:-101}"
    ;;
  *) echo 'Use check, train [variant seed environments updates], or eval checkpoint [test_seed]' >&2; exit 2 ;;
esac
