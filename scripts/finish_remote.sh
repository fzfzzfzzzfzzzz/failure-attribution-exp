#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export UV_CACHE_DIR="$PWD/.cache/uv-remote"
export UV_PYTHON_INSTALL_DIR="$PWD/.cache/python"
export UV_SYSTEM_CERTS=true
export UV_HTTP_TIMEOUT=90
export TMPDIR="$PWD/.cache/tmp"
./uv pip install --python .venv-kev/bin/python --no-deps .cache/cuda-wheels/*.whl
./uv pip install --python .venv-kev/bin/python --find-links .cache/linux-wheels -e './vendor/kev[serve]' 'transformers==5.22.1' 'peft==0.21.2' 'pyyaml==6.0.3' 'pytest==9.1.1' 'torch==2.6.0'
./uv pip install --python .venv-kev/bin/python -e . --no-deps
./uv pip freeze --python .venv-kev/bin/python > results/environment/requirements-kev-remote.lock.txt
CUDA_VISIBLE_DEVICES=0 .venv-kev/bin/python scripts/environment_probe.py
