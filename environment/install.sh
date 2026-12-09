#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
: "${ISAAC_GYM_ROOT:?Set ISAAC_GYM_ROOT to the unpacked Preview 4 SDK}"
test -f "$ISAAC_GYM_ROOT/python/setup.py"
base_python=${PYTHON38:-python3.8}
"$base_python" -c 'import sys; assert sys.version_info[:3] == (3,8,20), sys.version'
"$base_python" -m venv .venv
py=.venv/bin/python
export PATH="$PWD/.venv/bin:$PATH"
"$py" -m pip install pip==24.3.1 setuptools==75.3.0 wheel==0.45.1
"$py" -m pip install -r environment/requirements.txt
"$py" -m pip install --no-deps "$ISAAC_GYM_ROOT/python"
FORCE_CUDA=1 "$py" -m pip install --no-build-isolation --no-deps 'pytorch3d @ git+https://github.com/facebookresearch/pytorch3d.git@v0.7.4'
