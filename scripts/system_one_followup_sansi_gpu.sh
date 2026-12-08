#!/usr/bin/env bash
# Run a previously frozen panel using the exact archived 2026-12-03 native stack on lab158.
set -euo pipefail
size=${1:?supply 26 or 14}
card=${2:?supply physical GPU number}
previous=/data/fangc/system_one_math_sansi_20261203
target=/data/fangc/system_one_followup_20261204/sansi
case "$size" in
  26) model=sansi-2.6b; adapter=adapter_verified; bb=backbone ;;
  14) model=sansi-1.4b; adapter=adapter14; bb=backbone14 ;;
  *) exit 2 ;;
esac
py=/home/fangc/failure-attribution-p2-20261104/.venv-p2/bin/python
out="$target/sansi$size"
mkdir -p "$out"
cd "$previous"
export PYTHONPATH="$previous/deps:$previous"
export HF_HOME="$previous/hf"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export CUDA_VISIBLE_DEVICES="$card"
printf '%s\n' '796e48b768e7eb9de2c53f2b87d9fd9a6c16abb0b82a4e2c17907ccb8c6d7a11  sansi_validation.jsonl' | (cd "$target" && sha256sum -c -)
nvidia-smi -i "$card" --query-gpu=index,name,uuid,driver_version --format=csv > "$out/gpu.csv"
"$py" -u scripts/system_one_math_run.py --input "$target/sansi_validation.jsonl" --smoke inputs/smoke.jsonl --model "$model" --loops 8 --model-dir "$previous/$adapter" --backbone-dir "$previous/$bb" --protocol "lab158 RTX3090 GPU$card; native BF16; eight calibrated loops; batch=1; fresh input; synchronized" --out "$out"
"$py" scripts/system_one_math_sansi.py parity --input "$out/predictions.jsonl" --model "$model" --model-dir "$previous/$adapter" --backbone-dir "$previous/$bb" --out "$out/native_parity.json"
tar -czf "$target/sansi$size.tgz" -C "$target" "sansi$size"
