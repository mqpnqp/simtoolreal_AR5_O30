#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
: "${ISAAC_GYM_ROOT:?Set ISAAC_GYM_ROOT to the Isaac Gym Preview 4 directory}"
python=${SIMTOOLREAL_PYTHON:-"$root/.venv/bin/python"}
export PATH="$(dirname -- "$python"):$PATH"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$root/scripts/local_gym/adapter:$root/src/rl_games:$root/src:$root:$ISAAC_GYM_ROOT/python${SIMTOOLREAL_EXTRA_PYTHONPATH:+:$SIMTOOLREAL_EXTRA_PYTHONPATH}"
python_lib=$("$python" -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR"))')
export LD_LIBRARY_PATH="$python_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-"$root/runs/runtime_cache/torch_extensions"}
mkdir -p "$TORCH_EXTENSIONS_DIR"
export HYDRA_FULL_ERROR=1 PYTHONFAULTHANDLER=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-4} MAX_JOBS=${MAX_JOBS:-4}
cd "$root"
exec "$python" "$@"
