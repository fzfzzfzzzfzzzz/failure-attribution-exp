"""Load archived original-order pairs and full-menu reorderings without opening answer keys."""
from itertools import combinations, permutations
import math
from pathlib import Path

from kev4b_signal_design import read, rowkey


RESULTS = Path(__file__).resolve().parents[1] / "results"
ARCHIVE = RESULTS / "kev4b_complement_20261202"
PROBABILITY = RESULTS / "kev4b_probability_20261202"
TRAIN_LABELS = PROBABILITY / "old_labels.jsonl"
EVAL_LABELS = PROBABILITY / "labels.jsonl"
BUNDLE_PATHS = [ARCHIVE / f"{part}_bundles.jsonl" for part in ("old", "new")]
IDS = list("ABCDE")


def checked_view(view, size):
    order = view["order"]
    if (view["display"] != order or len(order) != size or
            len(set(order)) != size or not set(order).issubset(IDS) or
            len(view["logits"]) != size or not all(map(math.isfinite, view["logits"]))):
        raise ValueError(f"Invalid semantic IDs or scores for menu {order!r}")
    return {"order":order, "logits":view["logits"]}


def extract(row):
    original = checked_view(row["original"], 5)
    if row["pool"] != IDS or original["order"] != IDS:
        raise ValueError(f"Unexpected baseline for {rowkey(row)}")
    menus = [checked_view(view, 5) for view in row["permutations"]]
    if len(menus) != 11 or len({tuple(v["order"]) for v in menus}) != 11 or original not in menus:
        raise ValueError(f"Incomplete or duplicate complete-menu schedule for {rowkey(row)}")
    orders = [view for view in menus if view["order"] != IDS]
    pairs = [checked_view(view, 2) for view in row["pairs_a"] + row["pairs_b"]]
    by_pair = {tuple(view["order"]):view for view in pairs}
    if len(pairs) != 20 or set(by_pair) != set(permutations(IDS, 2)):
        raise ValueError(f"Incomplete or duplicate pair schedule for {rowkey(row)}")
    # Deleting three candidates from ABCDE leaves the two survivors in this order.
    deletions = [by_pair[order] for order in combinations(IDS, 2)]
    fields = ("dataset", "qid", "group", "split", "source_split", "pool")
    return {**{k:row[k] for k in fields},
            "original":original, "orders":orders, "deletions":deletions}


def load_panels():
    train, test = ([extract(row) for row in read(path)] for path in BUNDLE_PATHS)
    ids = {rowkey(r) for r in train + test}
    train_groups = {r["group"] for r in train}
    test_groups = {r["group"] for r in test}
    if len(ids) != len(train) + len(test) or not train_groups.isdisjoint(test_groups):
        raise ValueError("Duplicated questions or group overlap between training and evaluation")
    schedules = {tuple(tuple(v["order"]) for v in r["orders"]) for r in train + test}
    if len(schedules) != 1:
        raise ValueError("Full-order query schedules differ between questions")
    return train, test
