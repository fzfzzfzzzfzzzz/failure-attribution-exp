"""Compare full-list scoring, output masking and short-list rescoring on the same traces."""

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path

import numpy as np


ARMS = ("dependency", "topk", "random", "drop_lowest")
MATCHED = ("dependency", "topk", "random")
STAGES = (("a", "b"), ("b", "c"), ("a", "c"))
SEED = 20261210
DRAWS = 10_000


def rows(path):
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_csv(path, entries):
    with path.open("w", encoding="utf-8", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=list(entries[0]))
        out.writeheader()
        out.writerows(entries)


def trace_key(row):
    return row["dataset"], row["qid"], row["model"]


def index_panels(path):
    panels = defaultdict(dict)
    expected_keys = set()
    for row in rows(path):
        key, arm = trace_key(row), row["arm"]
        require(arm in ARMS and arm not in panels[key], f"Unknown or duplicate arm: {key} {arm}")
        full, order = tuple(row["original_order"]), tuple(row["order"])
        require(row["group"] and len(set(full)) == len(full) and order
                and tuple(item for item in full if item in order) == order,
                f"Invalid order/group: {key} {arm}")
        panels[key][arm] = row
        expected_keys.add((*key, full))
        if len(order) > 1:
            expected_keys.add((*key, order))
    require(panels, "No panels")
    for key, arms in panels.items():
        require(set(arms) == set(ARMS), f"Incomplete arms: {key}")
        require(len({tuple(r["original_order"]) for r in arms.values()}) == 1
                and len({r["group"] for r in arms.values()}) == 1, f"Baseline mismatch: {key}")
        require(len({len(arms[a]["order"]) for a in MATCHED}) == 1, f"Unmatched K: {key}")
    return panels, expected_keys


def index_predictions(paths, needed):
    predictions = {}
    for path in paths:
        for row in rows(path):
            key = (*trace_key(row), tuple(row["order"]))
            if key not in needed:
                continue
            ids, logits = key[-1], tuple(row["logits"])
            require(len(logits) == len(ids) and all(math.isfinite(x) for x in logits),
                    f"Invalid logits: {key}")
            pred = ids[logits.index(max(logits))]
            require(pred == row["prediction"], f"Argmax mismatch: {key}")
            require(key not in predictions or predictions[key] == logits, f"Conflicting predictions: {key}")
            predictions[key] = logits
    missing = needed.difference(predictions)
    require(not missing, f"Missing {len(missing)} predictions, e.g. {next(iter(missing), None)}")
    return predictions


def score_items(panels, predictions, labels, arm_names=ARMS, topk_arms=("topk",)):
    paired = []
    for key, arms in sorted(panels.items()):
        dataset, qid, model = key
        full = tuple(arms[arm_names[0]]["original_order"])
        gold = labels[dataset, qid]
        require(gold and set(gold) <= set(full), f"Unscorable gold: {key}")
        logits = dict(zip(full, predictions[(*key, full)]))
        a = max(full, key=logits.get)
        rank = sorted(full, key=logits.get, reverse=True)
        for arm in arm_names:
            row = arms[arm]
            order = tuple(row["order"])
            b = max(order, key=logits.get, default=None)
            native_selection = row.get("selector_model", model) == model
            if arm in topk_arms and native_selection:
                require(set(order) == set(rank[:len(order)]), f"Invalid topk: {key}")
            if arm == "drop_lowest" and native_selection:
                require(len(order) == len(full) - 1 and set(order) == set(rank[:-1]), f"Invalid drop_lowest: {key}")
            if len(order) <= 1:
                c = order[0] if order else None
            else:
                values = predictions[(*key, order)]
                c = order[values.index(max(values))]
            require(a not in order or b == a, f"Mask changed surviving winner: {key}")
            paired.append(dict(dataset=dataset, qid=qid, model=model, group=row["group"], arm=arm,
                               original_order=json.dumps(full), order=json.dumps(order),
                               original_k=len(full), retained_k=len(order), gold=json.dumps(gold),
                               gold_retained=bool(set(gold).intersection(order)), a_retained=a in order,
                               a=a, b=b, c=c, a_correct=a in gold, b_correct=b in gold, c_correct=c in gold))
    return paired


def bootstrap(data):
    """Resample entire source task groups, retaining trace weights within each draw."""
    groups = sorted({r["group"] for r in data})
    indices = {g: i for i, g in enumerate(groups)}
    which = np.array([indices[r["group"]] for r in data])
    rng = np.random.default_rng(SEED)
    weights = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=DRAWS)
    denominator = weights @ np.bincount(which)

    def estimate(values):
        totals = np.bincount(which, weights=values)
        lower, upper = np.quantile(100 * (weights @ totals) / denominator, [.025, .975])
        return [float(100 * np.mean(values)), float(lower), float(upper)]

    return estimate


def add_interval(result, prefix, interval):
    for suffix, value in zip(("_pp", "_ci_low", "_ci_high"), interval):
        result[prefix + suffix] = value


def summarize(data):
    stats = bootstrap(data)
    first = data[0]
    result = dict(dataset=first["dataset"], model=first["model"], arm=first["arm"], traces=len(data),
                  groups=len({r["group"] for r in data}), mean_k=np.mean([r["retained_k"] for r in data]),
                  singleton=sum(r["retained_k"] == 1 for r in data),
                  gold_retained=sum(r["gold_retained"] for r in data), a_retained=sum(r["a_retained"] for r in data))
    for stage in "abc":
        result[stage + "_correct"] = sum(r[stage + "_correct"] for r in data)
    for before, after in STAGES:
        pair = before + after
        transitions = Counter((r[before + "_correct"], r[after + "_correct"]) for r in data)
        gains, harms = transitions[False, True], transitions[True, False]
        result[pair + "_gain"] = gains
        result[pair + "_harm"] = harms
        result[pair + "_wrong_switch"] = sum(not r[before + "_correct"] and not r[after + "_correct"]
                                             and r[before] is not None and r[after] is not None
                                             and r[before] != r[after] for r in data)
        delta = [int(r[after + "_correct"]) - int(r[before + "_correct"]) for r in data]
        require(sum(delta) == gains - harms, f"Count mismatch: {pair}")
        add_interval(result, pair + "_delta", stats(delta))
    result["ac_harm_gold_retained"] = sum(r["a_correct"] and not r["c_correct"] and r["gold_retained"]
                                          for r in data)
    result["ac_harm_gold_lost"] = result["ac_harm"] - result["ac_harm_gold_retained"]
    result["ac_harm_a_retained"] = sum(r["a_correct"] and not r["c_correct"] and r["a_retained"]
                                       for r in data)
    result["ac_original_correct_both_retained"] = sum(r["a_correct"] and r["a_retained"]
                                                       and r["gold_retained"] for r in data)
    result["ac_original_wrong_both_retained"] = sum(not r["a_correct"] and r["a_retained"]
                                                     and r["gold_retained"] for r in data)
    result["ac_gain_a_retained"] = sum(not r["a_correct"] and r["c_correct"] and r["a_retained"]
                                       for r in data)
    result["ac_gain_a_lost"] = result["ac_gain"] - result["ac_gain_a_retained"]
    return result


def compare_rules(index):
    comparisons = []
    for (dataset, model, arm), left in sorted(index.items()):
        if arm not in MATCHED:
            continue
        for other in MATCHED[MATCHED.index(arm) + 1:]:
            right = index[dataset, model, other]
            require([r["qid"] for r in left] == [r["qid"] for r in right], "Rule alignment mismatch")
            result = dict(dataset=dataset, model=model, left=arm, right=other, traces=len(left))
            stats = bootstrap(left)
            for field in ("gold_retained", "b_correct", "c_correct"):
                delta = [int(x[field]) - int(y[field]) for x, y in zip(left, right)]
                result[field + "_left_only"] = delta.count(1)
                result[field + "_right_only"] = delta.count(-1)
                add_interval(result, field + "_difference", stats(delta))
            comparisons.append(result)
    return comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panels", required=True, type=Path)
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--predictions", required=True, nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    panels, needed = index_panels(args.panels)
    predictions = index_predictions(args.predictions, needed)
    labels = {}
    for row in rows(args.labels):
        key = row["dataset"], row["qid"]
        require(key not in labels, f"Duplicate label: {key}")
        require(isinstance(row["gold"], list) and len(row["gold"]) > 0,
                f"Expected list of accepted step IDs: {key}")
        labels[key] = row["gold"]
    for dataset, model in {(ds, m) for ds, _, m in panels}:
        expected = {qid for ds, qid in labels if ds == dataset}
        actual = {qid for ds, qid, m in panels if ds == dataset and m == model}
        require(actual == expected, f"Incomplete or unexpected trace IDs for {dataset}, {model}: "
                                    f"{len(expected - actual)} missing and {len(actual - expected)} extra")
    paired = score_items(panels, predictions, labels)
    by_arm = defaultdict(list)
    for row in paired:
        by_arm[row["dataset"], row["model"], row["arm"]].append(row)
    summaries = [summarize(items) for items in by_arm.values()]
    comparisons = compare_rules(by_arm)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "paired.csv", paired)
    write_csv(args.output / "summary.csv", summaries)
    write_csv(args.output / "matched_comparisons.csv", comparisons)
    print(f"Scored {len(panels)} model-trace pairs across {len(paired)} frozen shortlists")


if __name__ == "__main__":
    main()
