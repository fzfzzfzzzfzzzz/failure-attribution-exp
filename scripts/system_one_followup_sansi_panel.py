"""Freeze evaluation IDs without inspecting any model outputs or intermediate probabilities."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import unicodedata

from system_one_math_data import ROOT, OUT as PRIOR, freeze, read_rows, checksum

OUT = ROOT / "data/processed/system_one_followup_20261204"
PREVIOUS = ROOT / "results/system_one_math_20261203"
SEED = "system-one-followup-sansi-v1-20261204"
FORMAT = "native_math:60 per benchmark; controlled:32 per benchmark, shape and declared program depth"


def stem(text):
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", text).casefold())


def rank(label, value):
    return hashlib.sha256(f"{SEED}|{label}|{value}".encode()).hexdigest()


def cell(r):
    if r["group"] == "native_math":
        return r["benchmark"]
    return f"{r['benchmark']}:{r['shape']}:d{r['depth']}"


def main():
    excluded, stems = set(), set()
    prior_files = [PRIOR/"core.jsonl", PRIOR/"smoke.jsonl", PRIOR/"native_options_exploratory.jsonl"]
    for sub in ("new", "large_control", "diagnostics"):
        prior_files.extend(sorted((PREVIOUS/sub).rglob("predictions.jsonl")))
    for file in prior_files:
        for r in read_rows(file):
            if "base_id" in r:
                excluded.add(r["base_id"])
            if "question" in r:
                stems.add(stem(r["question"]))
    extended = PRIOR/"extended.jsonl"
    pools = defaultdict(list)
    for r in read_rows(extended):
        if r["group"] not in {"native_math", "controlled"} or r["variant"] != "original":
            continue
        if r["base_id"] in excluded or stem(r["question"]) in stems:
            continue
        pools[(r["group"],cell(r))].append(r)
    chosen, counts, available = [], {}, {}
    for (group, label), rows in sorted(pools.items()):
        target = 60 if group == "native_math" else 32
        available[label] = len(rows)
        selected = []
        for r in sorted(rows, key=lambda x:rank("sample",x["base_id"])):
            identity=stem(r["question"])
            if identity in stems:
                continue
            selected.append(r)
            stems.add(identity)
            if len(selected) == target:
                break
        counts[label]=len(selected)
        chosen.extend(selected)
    assert sum(x["group"]=="native_math" for x in chosen)==600
    assert len(counts)==20 and all(v>0 for v in counts.values())
    chosen.sort(key=lambda x:rank("display",x["base_id"]))
    assert len(chosen)==len({r["item_id"] for r in chosen})
    assert not ({r["base_id"] for r in chosen} & excluded)
    # The on-device panel carries only question, unchanged choices, official key, IDs and design strata.
    # Neither source solutions nor intermediate register values are serialized with inference input.
    keys = ("item_id","base_id","benchmark","group","split","variant","question","choices","gold",
            "option_ids","category","depth","shape","remaining_steps","cut")
    target = OUT/"sansi_validation.jsonl"
    rows = [{k:r[k] for k in keys if k in r} for r in chosen]
    if target.exists() and read_rows(target) != rows:
        raise RuntimeError("Refusing to replace a previously frozen panel")
    freeze(target,rows)
    freeze(OUT/"sansi_validation_manifest.json", dict(seed=SEED, rule=FORMAT, by_stratum=counts,
           eligible_by_stratum=available, groups=Counter(r["group"] for r in rows), panel_sha256=checksum(target),
           window="Previous 2026-12-03 System One math study; unique IDs and normalized stems",
           input_pool_sha256=checksum(extended),
           prior_files=[str(p.relative_to(ROOT)).replace("\\","/") for p in prior_files],
           excluded_ids=len(excluded),inference_fields=list(keys)))
    print(counts, checksum(target))


if __name__=="__main__":
    main()
