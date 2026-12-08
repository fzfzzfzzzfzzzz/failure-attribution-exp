"""Shared file integrity and paired resampling utilities for the three follow-up experiments."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/system_one_followup_20261204"
RESULT = ROOT / "results/system_one_followup_20261204"
PREVIOUS = ROOT / "data/processed/system_one_math_20261203"
SEED = 20261204


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def verified_run(folder, input_file, model, revision):
    cfg = json.loads((folder / "config.json").read_bytes())
    done = json.loads((folder / "complete.json").read_bytes())
    file = folder / "predictions.jsonl"
    if cfg["model"] != model or cfg["revision"] != revision or cfg["input_sha256"] != sha(input_file):
        raise ValueError(f"Model, revision or panel mismatch: {folder}")
    if done["sha256"] != sha(file):
        raise ValueError(f"Prediction hash mismatch: {file}")
    source, predictions = rows(input_file), rows(file)
    if done["rows"] != len(source) or len(source) != len(predictions):
        raise ValueError(f"Incomplete output: {file}")
    result = {}
    for item, pred in zip(source, predictions, strict=True):
        item_id = item["item_id"]
        if item_id in result or any(pred[k] != v for k,v in item.items()):
            raise ValueError(f"Duplicated or changed frozen row: {file}, {item_id}")
        probs = np.asarray(pred["probs"], dtype=float)
        if (pred["revision"] != revision or pred["model"] != model or len(probs) != len(item["choices"])
                or not np.isfinite(probs).all() or np.any(probs<0) or abs(probs.sum()-1) > .002
                or int(probs.argmax()) != pred["pred"] or pred["output_tokens"] != 0):
            raise ValueError(f"Invalid native decision: {file}, {item_id}")
        result[item_id] = pred
    return result


def stratified_samples(values, strata, draws=10000):
    """Equal-weighted stratum means, resampling paired items/programs jointly within each stratum."""
    array = np.asarray(values, dtype=float)
    groups = defaultdict(list)
    for i, key in enumerate(strata):
        groups[key].append(i)
    rng = np.random.default_rng(SEED)
    mean = np.zeros_like(array[0], dtype=float)
    bootstrap = np.zeros((draws, *array.shape[1:]), dtype=float)
    for key in sorted(groups):
        x = array[groups[key]]
        mean += x.mean(axis=0)
        # Bound memory when holding several arms on a few hundred items.
        for j in range(0,draws,250):
            size = min(250,draws-j)
            bootstrap[j:j+size] += x[rng.integers(0,len(x),(size,len(x)))].mean(axis=1)
    return mean/len(groups), bootstrap/len(groups)
