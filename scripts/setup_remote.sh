#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export UV_CACHE_DIR="$PWD/.cache/uv-remote"
export UV_PYTHON_INSTALL_DIR="$PWD/.cache/python"
export UV_NATIVE_TLS=true
export UV_HTTP_TIMEOUT=90
export TMPDIR="$PWD/.cache/tmp"
mkdir -p "$TMPDIR"
chmod u+x uv
./uv python install 3.13
./uv venv .venv-kev --python 3.13
./uv pip install --python .venv-kev/bin/python 'https://download-r2.pytorch.org/whl/cu124/torch-2.6.0%2Bcu124-cp313-cp313-linux_x86_64.whl' --index-url https://pypi.org/simple
./uv pip install --python .venv-kev/bin/python -e './vendor/kev[serve]' 'transformers==5.22.1' 'peft==0.21.2' 'pyyaml==6.0.3' 'pytest==9.1.1' 'torch==2.6.0'
./uv pip install --python .venv-kev/bin/python -e . --no-deps
./uv pip freeze --python .venv-kev/bin/python > results/environment/requirements-kev-remote.lock.txt
CUDA_VISIBLE_DEVICES=0 .venv-kev/bin/python scripts/environment_probe.py
