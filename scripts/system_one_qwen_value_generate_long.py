"""Replay the frozen worked-generation arm with its historical 1,536-token budget."""

import argparse
from collections import Counter
from pathlib import Path

import system_one_qwen_value_generate as original


SHORT = original.DEST
LENGTH = 1536
SOURCE = Path(__file__)
SHORT_FREEZE = original.freeze


def long_freeze():
    return {**SHORT_FREEZE(), "long_wrapper_sha256": original.file_hash(SOURCE),
            "design": "Post-primary completion-budget diagnostic; identical prompts and batch membership.",
            "short_output_sha256": "207fd85e07fe0d7f821dea3336e8992f1a732a235c46edb655f7dd06bfa5b633"}


def audit():
    short_path = SHORT / "predictions.jsonl"
    if original.file_hash(short_path) != long_freeze()["short_output_sha256"]:
        raise ValueError("Unexpected primary record")
    old = {r["opaque_id"]: r for r in original.rows(short_path)}
    long_path = original.DEST / "predictions.jsonl"
    new = original.rows(long_path)
    statuses = Counter()
    for row in new:
        prior = old[row["opaque_id"]]
        if (row["prompt_ids"] != prior["prompt_ids"] or row["prompt"] != prior["prompt"] or
                row["completion_ids"][:len(prior["completion_ids"])] != prior["completion_ids"]):
            raise ValueError("Generation prefix mismatch: " + row["opaque_id"])
        if prior["stop_reason"] != "length" and (
            row["completion_ids"] != prior["completion_ids"] or row["stop_reason"] != prior["stop_reason"]
        ):
            raise ValueError("Short early-stop prediction changed: " + row["opaque_id"])
        statuses[prior["stop_reason"] + "_to_" + row["stop_reason"]] += 1
    def batch_members(directory):
        batches = {}
        for shard in sorted(directory.glob("shard*.jsonl")):
            for record in original.rows(shard):
                key = (record["shard"], record["batch_index"])
                batches.setdefault(key, []).append(record["opaque_id"])
        return {tuple(members) for members in batches.values()}
    old_batches = batch_members(SHORT)
    if old_batches != batch_members(original.DEST):
        raise ValueError("Changed batch membership or order")
    original.write_json(original.DEST / "prefix_audit.json", dict(
        short_sha256=original.file_hash(short_path), long_sha256=original.file_hash(long_path),
        matching_prefixes=len(new), unchanged_early_stops=sum(r["stop_reason"] != "length" for r in old.values()),
        original_batches=len(old_batches), transitions=dict(statuses)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--shard", type=int)
    parser.add_argument("--gpu", type=int)
    args = parser.parse_args()
    original.DEST = SHORT.with_name("online_generate_1536")
    original.LIMIT = LENGTH
    original.N_SHARDS = 7
    original.freeze = long_freeze
    if args.collect:
        original.collect()
        audit()
    elif args.shard is not None and args.gpu is not None:
        original.run(args.shard, args.gpu)
    else:
        parser.error("Provide --collect or both --shard and --gpu")
