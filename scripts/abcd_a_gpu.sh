#!/usr/bin/env bash
# Run the local selector and original native KEV reader serially on one free GPU.
set -euo pipefail
study=/data/fangc/pruning_abcd_20261213/A
root=/home/fangc/failure-attribution-exp-20261104
qpython=/data/fangc/envs/vllm-0.8.5/bin/python
kpython="$root/.venv-kev/bin/python"
gpu=5
cd "$study"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$root/vendor/kev"
if [[ -n "${1:-}" ]]; then
    [[ "$1" =~ ^[0-9]+$ ]]
    while [[ -d "/proc/$1" ]]; do sleep 3; done
elif [[ ! -f selector_audit.json ]]; then
    [[ -z "$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)" ]]
    "$qpython" -B -u abcd_a_selector.py run --out . --gpu "$gpu" >selector.log 2>&1
fi
[[ -s selector_audit.json ]]
[[ -z "$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)" ]]
sha=$("$kpython" -B -c 'import json;print(json.load(open("protocol.json"))["kev"]["files"]["queries.jsonl"])')
"$kpython" -B -u kev_scale_stability_run.py run --size 4B --anchor --hf "$root/.cache/huggingface" \
    --gpus "$gpu" --out kev4 --sha256 "$sha" --questions queries.jsonl
"$kpython" -B -u kev_scale_stability_run.py merge --out kev4 --sha256 "$sha" --questions queries.jsonl
