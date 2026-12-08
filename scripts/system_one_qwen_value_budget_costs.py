"""Summarize measured generation time and token counts for the two frozen budgets."""

import argparse
import json
from collections import defaultdict
from statistics import mean, median

from system_one_qwen_value_generate import DEST, file_hash, rows, write_json


def summarize(folder):
    manifest = json.loads((folder / "manifest.json").read_bytes())
    output = folder / "predictions.jsonl"
    records = rows(output)
    if len(records) != manifest["records"] or file_hash(output) != manifest["predictions_sha256"]:
        raise ValueError("Incomplete inference records")
    batches = defaultdict(list)
    for record in records:
        batches[(record["shard"], record["batch_index"])].append(record)
    per_gpu = defaultdict(float)
    synchronized_steps = 0
    for (shard, _), members in batches.items():
        first = members[0]
        if not all(r["batch_seconds"] == first["batch_seconds"] and
                   r["batch_size"] == len(members) and
                   r["batch_generated_steps"] == first["batch_generated_steps"] for r in members):
            raise ValueError("Inconsistent per-batch timing")
        per_gpu[manifest["physical_gpus"][shard]] += first["batch_seconds"]
        synchronized_steps += first["batch_generated_steps"]
    total = sum(per_gpu.values())
    tokens = [r["n_generated_tokens"] for r in records]
    return dict(max_new_tokens=manifest["max_new_tokens"], predictions_sha256=manifest["predictions_sha256"],
                endpoints=len(records), batches=len(batches), gpu_count=len(per_gpu),
                total_generated_tokens=sum(tokens), mean_generated_tokens=mean(tokens), median_generated_tokens=median(tokens),
                total_batch_decoding_steps=synchronized_steps, total_batch_gpu_seconds=total,
                gpu_seconds_per_endpoint=total / len(records), gpu_seconds_by_device=dict(sorted(per_gpu.items())),
                longest_sum_of_batch_seconds_on_one_gpu=max(per_gpu.values()))


def summarize_budgets(long):
    short_stats, long_stats = summarize(DEST), summarize(long)
    write_json(long / "budget_cost_audit.json", dict(
        measurement="Sum of unique CUDA-synchronized model.generate call durations, with warm-up, model loading and transfer excluded. Different GPU counts preclude interpreting this as a wall-time speedup or single-request latency.",
        short=short_stats, long=long_stats,
        gpu_seconds_ratio=long_stats["total_batch_gpu_seconds"] / short_stats["total_batch_gpu_seconds"],
        token_ratio=long_stats["total_generated_tokens"] / short_stats["total_generated_tokens"]))


def physical_batches(folder):
    seconds_by_members = {}
    for shard in sorted(folder.glob("shard*.jsonl")):
        grouped = defaultdict(list)
        for row in rows(shard):
            grouped[row["batch_index"]].append(row)
        for group in grouped.values():
            key = tuple(r["opaque_id"] for r in group)
            elapsed = group[0]["batch_seconds"]
            if key in seconds_by_members or any(r["batch_size"] != len(group) or
                                              r["batch_seconds"] != elapsed for r in group):
                raise ValueError("Inconsistent timed batch")
            seconds_by_members[key] = elapsed
    return seconds_by_members


def summarize_visible(long):
    visible = DEST.with_name("online_visible_1536")
    old_batches = physical_batches(long)
    replayed = physical_batches(visible)
    if not replayed.keys() <= old_batches.keys() or len(replayed) != 28 or len(old_batches) != 52:
        raise ValueError("Expected 28 exact historical batches for the completion audit")
    unchanged = {key: seconds for key, seconds in old_batches.items() if key not in replayed}
    tokens = [r["n_generated_tokens"] for r in rows(visible / "predictions.jsonl")]
    total = sum(replayed.values()) + sum(unchanged.values())
    write_json(visible / "budget_cost_audit.json", dict(
        predictions_sha256=file_hash(visible / "predictions.jsonl"), total_generated_tokens=sum(tokens),
        mean_generated_tokens=mean(tokens), median_generated_tokens=median(tokens), endpoints=len(tokens),
        actual_supplementary_replay_gpu_seconds=sum(replayed.values()), replayed_batches=len(replayed),
        reused_historical_batch_gpu_seconds=sum(unchanged.values()), reused_batches=len(unchanged),
        reconstructed_full_panel_gpu_seconds=total, reconstructed_gpu_seconds_per_endpoint=total/len(tokens),
        measurement="CUDA-synchronized generation only. Full-panel accounting combines measured replay time for 28 complete batches and the prior measurement for 24 untouched batches. Separate runs, no single-request wall-time estimate."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--visible", action="store_true")
    args = parser.parse_args()
    long = DEST.with_name("online_generate_1536")
    if args.visible:
        summarize_visible(long)
    else:
        summarize_budgets(long)
