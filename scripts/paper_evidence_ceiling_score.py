"""Score the offline, label-aware evidence ceiling for the frozen 0/1/2-action menu."""

import argparse
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LABELS = ROOT / "data/private_labels/p3_formal_v1/train1181.jsonl"


def records(path):
    with path.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, start=1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"Invalid JSON at {path}:{line_number}") from error


def load_labels(path, wanted):
    labels = {}
    for row in records(path):
        trace_id = row["_meta"]["id"]
        if trace_id not in wanted:
            continue
        if trace_id in labels:
            raise ValueError(f"Duplicate private label for {trace_id}")
        question = row["questions"]["decisive_step"]
        target = question["target"]
        if isinstance(target, dict):
            gold = {choice for choice, weight in target.items() if weight > 0}
        elif isinstance(target, list):
            gold = set(target)
        else:
            gold = {target}
        criteria = set(question["criteria"]) if "criteria" in question else None
        if (not gold or any(not isinstance(key, str) or not key for key in gold)
                or (criteria is not None and not gold.issubset(criteria))):
            raise ValueError(f"Invalid decisive_step target for {trace_id}")
        labels[trace_id] = gold, criteria
    if wanted - labels.keys():
        raise ValueError(f"Missing labels for {sorted(wanted - labels.keys())}")
    return labels


def score_case(plan, rows, gold, criteria):
    trace_id = plan["trace_id"]
    actions = [action["id"] for action in plan["actions"]]
    if any(type(key) not in (str, int) for key in actions) or len(set(actions)) != len(actions):
        raise ValueError(f"Invalid or duplicate planned action ID for {trace_id}")
    order = {key: i for i, key in enumerate(actions)}
    expected = [subset for size in range(3) for subset in combinations(actions, size)]
    observations = defaultdict(list)
    invalid_subsets = []
    for row in rows:
        subset = row.get("subset")
        if (not isinstance(subset, list) or len(subset) > 2
                or any(type(key) not in (str, int) or key not in order for key in subset)
                or len(set(subset)) != len(subset)):
            invalid_subsets.append(subset)
            continue
        key = tuple(sorted(subset, key=order.__getitem__))
        choice = row.get("choice")
        has_error = (row.get("error") or row.get("ok") is False or row.get("valid") is False
                     or row.get("status") in ("error", "failed", "invalid", "timeout"))
        valid = (not has_error and isinstance(choice, str) and bool(choice)
                 and (criteria is None or choice in criteria))
        observations[key].append(choice if valid else None)

    branches = []
    hitting_subsets = []
    for subset in expected:
        values = observations[subset]
        valid_choices = sorted({value for value in values if value is not None})
        if len(valid_choices) == 1:
            status = "valid"
        elif valid_choices:
            status = "conflicting"
        else:
            status = "invalid" if values else "missing"
        choice = valid_choices[0] if status == "valid" else None
        hit = choice in gold if choice is not None else None
        branches.append(dict(subset=list(subset), status=status, choice=choice, hit=hit,
                             records=len(values), invalid_records=values.count(None),
                             distinct_valid_choices=valid_choices))
        if hit:
            hitting_subsets.append(list(subset))

    status_counts = Counter(branch["status"] for branch in branches)
    complete = status_counts["valid"] == len(expected) and not invalid_subsets
    min_reads = min(map(len, hitting_subsets), default=None)
    hit_at_most = [min_reads is not None and min_reads <= budget for budget in range(3)]
    baseline_hit = branches[0]["hit"]
    return dict(trace_id=trace_id, group_id=plan["group_id"], gold_choices=sorted(gold),
                complete=complete, n_expected_subsets=len(expected), n_result_rows=len(rows),
                subset_status_counts=dict(status_counts), unexpected_subsets=invalid_subsets,
                baseline_hit=baseline_hit, observed_hitting_subsets=hitting_subsets,
                minimum_reads_to_hit=min_reads if complete else None,
                hit_at_most=hit_at_most if complete else None,
                rescued_within_two=(not baseline_hit and hit_at_most[2]) if complete else None,
                needs_two=(min_reads == 2) if complete else None, branches=branches)


def fraction(count, denominator):
    return {"count": count, "denominator": denominator,
            "fraction": count / denominator if denominator else None}


def score(assay_dir, label_path):
    plans = list(records(assay_dir / "public_plan.jsonl"))
    ids = {plan["trace_id"] for plan in plans}
    if len(ids) != len(plans) or not plans:
        raise ValueError("The public plan must be nonempty and have unique trace IDs")
    labels = load_labels(label_path, ids)
    by_trace = defaultdict(list)
    for row in records(assay_dir / "results.jsonl"):
        if row["trace_id"] not in ids:
            raise ValueError(f"Unplanned result trace {row['trace_id']}")
        by_trace[row["trace_id"]].append(row)
    cases = [score_case(plan, by_trace[plan["trace_id"]], *labels[plan["trace_id"]])
             for plan in plans]
    complete = [case for case in cases if case["complete"]]
    hits = [sum(case["hit_at_most"][budget] for case in complete) for budget in range(3)]
    n = len(complete)
    rescued = hits[2] - hits[0]
    summary = dict(
        metric="Label-aware existence of a correct native decisive-step choice among the fixed subsets.",
        denominator_policy="All budget comparisons use the same complete traces. At most includes the empty subset.",
        n_planned=len(cases), n_complete=n, n_incomplete=len(cases) - n,
        incomplete_ids=[case["trace_id"] for case in cases if not case["complete"]],
        n_groups_planned=len({case["group_id"] for case in cases}),
        n_groups_complete=len({case["group_id"] for case in complete}),
        no_evidence=fraction(hits[0], n), at_most_one=fraction(hits[1], n),
        at_most_two=fraction(hits[2], n),
        rescued_within_one=fraction(hits[1] - hits[0], n),
        rescued_within_two=fraction(rescued, n),
        rescued_share_of_baseline_misses=fraction(rescued, n - hits[0]),
        needs_two=fraction(hits[2] - hits[1], n), no_hit_within_two=fraction(n - hits[2], n),
        n_observation_rows=sum(case["n_result_rows"] for case in cases),
        n_redundant_valid_rows=sum(branch["records"] - branch["invalid_records"]
                                   - len(branch["distinct_valid_choices"])
                                   for case in cases for branch in case["branches"]),
        n_invalid_rows=sum(len(case["unexpected_subsets"])
                           + sum(branch["invalid_records"] for branch in case["branches"])
                           for case in cases),
    )
    with (assay_dir / "per_trace.jsonl").open("w", encoding="utf-8") as stream:
        for case in cases:
            print(json.dumps(case, ensure_ascii=False, allow_nan=False), file=stream)
    (assay_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assay-dir", required=True, type=Path)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    args = parser.parse_args()
    print(json.dumps(score(args.assay_dir, args.labels), indent=2, ensure_ascii=False))
