#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export UV_CACHE_DIR="$PWD/.cache/uv-wsl"
export UV_NATIVE_TLS=true
export UV_HTTP_TIMEOUT=60
export TMPDIR="$PWD/.cache/tmp"
mkdir -p "$TMPDIR"
.venv-kev-wsl/bin/uv pip install --python .venv-kev-wsl/bin/python --no-deps .cache/cuda-wheels/*.whl
bash scripts/setup_kev_wsl.sh
