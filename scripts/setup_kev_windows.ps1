$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$env:UV_CACHE_DIR = Join-Path (Get-Location).Path '.cache\uv'
$env:UV_PYTHON_INSTALL_DIR = Join-Path (Get-Location).Path '.cache\python'
$taskPython = '.venv-kev-windows/Scripts/python.exe'
uv pip install --python $taskPython 'https://download-r2.pytorch.org/whl/cu124/torch-2.6.0%2Bcu124-cp312-cp312-win_amd64.whl' --index-url https://pypi.org/simple
if ($LASTEXITCODE -ne 0) { throw 'Torch install failed' }
uv pip install --python $taskPython -e './vendor/kev[serve]' 'transformers==5.22.1' 'peft==0.21.2' 'pyyaml==6.0.3' 'torch==2.6.0' 'pytest==9.1.1'
if ($LASTEXITCODE -ne 0) { throw 'Kev install failed' }
uv pip install --python $taskPython -e . --no-deps
uv pip freeze --python $taskPython | Set-Content -LiteralPath results/environment/requirements-kev-windows.lock.txt -Encoding utf8
& $taskPython scripts/environment_probe.py
