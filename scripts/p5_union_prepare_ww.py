"""Prepare locked Who&When inputs whose locators already contain the source path."""

import argparse
from collections import defaultdict
from pathlib import Path

from p5_union_pilot import GATE, OUT, PUBLIC, ROOT, frozen, source_hashes
from p5_raw_edges import public_log_entry
from p2_common import body_hash
from fa_exp.io import digest, read_json, read_jsonl, sha256_file, write_json


def prepare(dev_plan_path, metrics_path, output):
    protocol = frozen()
    protocol_hash = digest(protocol)
    dev = read_json(dev_plan_path)
    metrics = read_json(metrics_path)
    if (dev["split"] != "dev" or metrics["split"] != "dev" or not metrics["heldout_allowed"]
            or metrics["gate_rule"] != GATE or dev["source"] != source_hashes()
            or metrics["source"] != dev["source"] or metrics["p3_protocol_hash"] != protocol_hash
            or dev["p3_protocol_hash"] != protocol_hash):
        raise ValueError("development result did not authorize the locked split")

    split = "ww_locked"
    ids = protocol["splits"][split]
    wanted = set(ids)
    audit = list(read_jsonl(OUT / "input_audit.jsonl"))
    if digest(audit) != protocol["input_audit_hash"]:
        raise ValueError("P3 public input audit changed")
    audits = {row["trace_id"]: row for row in audit if row["trace_id"] in wanted}
    canonical = {row["trace_id"]: row["steps"] for row in read_jsonl(ROOT / "data/processed/traces.jsonl")
                 if row["trace_id"] in wanted}
    locators = defaultdict(dict)
    for row in read_jsonl(ROOT / "data/processed/step_mapping.jsonl"):
        if row["trace_id"] in wanted:
            locators[row["trace_id"]][row["canonical_step_id"]] = row["source_locator"]
    manifest = ROOT / "data/splits/frozen_manifest.json"
    if sha256_file(manifest) != protocol["original_manifest_sha256"]:
        raise ValueError("original dataset freeze changed")
    hashes = {row["path"]: row["sha256"] for row in read_json(manifest)["ww_files"]}

    cases = []
    for trace_id in ids:
        expected = audits[trace_id]
        steps = canonical[trace_id]
        request = read_json(PUBLIC / split / f"{trace_id}.json")
        if body_hash(request) != expected["request_sha256"] or expected["input_tokens"] > 8192:
            raise ValueError(f"P3 request changed: {trace_id}")
        if set(locators[trace_id]) != {step["step_id"] for step in steps}:
            raise ValueError(f"missing raw step mapping: {trace_id}")
        coordinates = [locators[trace_id][step["step_id"]].split("#/history/", 1) for step in steps]
        paths = {parts[0] for parts in coordinates}
        if len(paths) != 1:
            raise ValueError(f"steps map to different raw files: {trace_id}")
        relative = paths.pop()
        path = ROOT / relative
        if relative not in hashes or sha256_file(path) != hashes[relative]:
            raise ValueError(f"raw file does not match the dataset freeze: {trace_id}")
        history = read_json(path)["history"]
        headers, raw = [], []
        for step, (_, index) in zip(steps, coordinates, strict=True):
            entry = history[int(index)]
            if str(entry.get("content", "")) != step["content"]:
                raise ValueError(f"raw content is misaligned: {trace_id}")
            header = {key: step[key] for key in ("step_id", "agent_id", "kind")}
            headers.append(header)
            raw.append(public_log_entry(entry, header))
        cases.append(dict(trace_id=trace_id, subset=expected["subset"], group_id=expected["group_id"],
                          request=request, headers=headers, raw_steps=raw, sha256=expected["request_sha256"],
                          input_tokens=expected["input_tokens"], truncated=expected["truncated"]))

    plan = dict(**{k: value for k, value in dev.items() if k not in
                   {"split", "heldout_allowed", "dev_metrics_sha256", "cases"}},
                split=split, heldout_allowed=True, dev_metrics_sha256=sha256_file(metrics_path), cases=cases,
                public_loader_sha256=sha256_file(__file__))
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "plan.json", plan)
    print(f"{split}: {len(cases)} verified public requests, plan SHA256 {sha256_file(output / 'plan.json')}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-plan", type=Path, required=True)
    parser.add_argument("--dev-metrics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.dev_plan, args.dev_metrics, args.output)
