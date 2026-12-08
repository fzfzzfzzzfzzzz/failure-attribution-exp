"""Read the five full-menu reorders and five order-preserving single deletions."""
import math
from collections import Counter
from pathlib import Path

from kev4b_signal_design import read, rowkey


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/kev4b_signal_search_20261201"
LABELS = {
    "old": ROOT / "results/choice_response_20261201/labels.jsonl",
    "new": SOURCE / "labels.jsonl",
}
DATASETS = ("AQuA-RAT", "CommonsenseQA")
POOL = "ABCDE"


def extract(row):
    assert row["model"] == "native" and row["condition"] == "full"
    pool = row["pool"]
    assert pool == list(POOL)
    full = {tuple(view["order"]): view for view in row["full"]}
    assert len(full) == len(row["full"])
    original = full[tuple(pool)]
    assert row["full"][0] == original
    orders = [full[tuple(pool[::-1])]]
    orders.extend(full[tuple(pool[i:] + pool[:i])] for i in range(1, len(pool)))
    by_omitted = {v["omit"]: v for v in row["cross"] if v["parent"] == 0}
    assert set(by_omitted) == set(pool) and sum(v["parent"] == 0 for v in row["cross"]) == len(pool)
    deletions = [by_omitted[i] for i in pool]
    for i, view in zip(pool, deletions, strict=True):
        assert view["order"] == [other for other in pool if other != i]
    for view in [original, *orders, *deletions]:
        assert view.get("display", view["order"]) == view["order"]
        assert len(view["order"]) == len(view["logits"]) and all(map(math.isfinite, view["logits"]))
    assert len({tuple(v["order"]) for v in [original, *orders, *deletions]}) == 11
    return {**{k: row[k] for k in ("dataset", "qid", "group", "split", "pool")},
            "original": original, "orders": orders, "deletions": deletions}


def load_panels():
    panels = []
    for name, per_dataset in (("old", 116), ("new", 96)):
        rows = [extract(q) for q in read(SOURCE / f"{name}_bundles.jsonl")]
        assert Counter(q["dataset"] for q in rows) == dict.fromkeys(DATASETS, per_dataset)
        assert len(set(map(rowkey, rows))) == len(rows)
        panels.append(rows)
    old, new = panels
    assert set(map(rowkey, old)).isdisjoint(map(rowkey, new))
    assert {r["group"] for r in old}.isdisjoint(r["group"] for r in new)
    return old, new
