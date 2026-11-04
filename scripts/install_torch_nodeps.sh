#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export UV_CACHE_DIR="$PWD/.cache/uv-wsl"
TORCH_URL="$(cat results/environment/torch-wheel-url.txt)"
.venv-kev-wsl/bin/uv pip install --python .venv-kev-wsl/bin/python --no-deps "$TORCH_URL"
