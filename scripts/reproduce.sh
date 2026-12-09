#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
cd "$root"
run() { bash scripts/local_gym/python.sh -B "$@"; }
entry=src/experiments/qualified_wrist_full_scale_20261129
if [[ $# == 0 ]]; then
  printf 'Use verify, train, replay, smoke, evaluate or score\n' >&2; exit 2
fi
command=$1
shift
case "$command" in
  verify|replay|smoke|evaluate)
    if [[ ! -f checkpoints/ar5_o30_epoch_071950_rank0.pth ]]; then
      printf 'Missing checkpoint. Run: bash scripts/download_checkpoint.sh\n' >&2
      exit 1
    fi ;;
esac
case "$command" in
  verify)
    sha256sum -c checkpoints/SHA256SUMS
    "${SIMTOOLREAL_PYTHON:-$root/.venv/bin/python}" -B -m pytest -q -p no:cacheprovider src/stage1_eval/test_protocol_2cm.py
    ;;
  train) run "$entry/launch_verified.py" --output "$@" ;;
  replay) run "$entry/replay.py" --output "$@" ;;
  smoke) run src/stage1_eval/run.py --smoke-steps 12 --output "$@" ;;
  evaluate) run src/stage1_eval/run.py --output "$@" ;;
  score) "${SIMTOOLREAL_PYTHON:-$root/.venv/bin/python}" -B src/stage1_eval/score.py "$@" ;;
  *) printf 'Use verify, train, replay, smoke, evaluate or score\n' >&2; exit 2 ;;
esac
