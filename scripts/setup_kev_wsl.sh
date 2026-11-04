#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export UV_CACHE_DIR="$PWD/.cache/uv-wsl"
export TMPDIR="$PWD/.cache/tmp"
mkdir -p "$TMPDIR"
UV="$PWD/.venv-kev-wsl/bin/uv"
PY="$PWD/.venv-kev-wsl/bin/python"
export UV_HTTP_TIMEOUT=60
export UV_NATIVE_TLS=true
# Official cu124 index redirects NVIDIA dependency wheels to pypi.nvidia.cn,
# which times out here. Pin the official torch wheel; resolve its deps on PyPI.
TORCH_URL="$(cat results/environment/torch-wheel-url.txt)"
"$UV" pip install --python "$PY" "$TORCH_URL" --index-url https://pypi.org/simple
"$UV" pip install --python "$PY" -e './vendor/kev[serve]' 'transformers==5.22.1' 'peft==0.21.2' 'pyyaml==6.0.3' 'pytest==9.1.1' 'torch==2.6.0'
"$UV" pip install --python "$PY" -e . --no-deps
"$UV" pip freeze --python "$PY" > results/environment/requirements-kev-wsl.lock.txt
"$PY" -c 'import torch,transformers,peft; print(torch.__version__,transformers.__version__,peft.__version__,torch.cuda.is_available()); print(torch.cuda.get_device_name()); print(torch.ones(8,device="cuda").sum())'
