"""Read-only audit of tree ranks, eligibility and graph coverage in experiment D."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[2] / "results"
D = RESULTS / "pruning_abcd_20261213/D/gpu"
ROUTING = RESULTS / "kev_pruning_20261210/routing"
ARMS = ("full", "hybrid", "masprism_top3", "triage", "dependency")


def sealed(path, digest):
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == digest
    return [json.loads(row) for row in raw.decode("utf-8-sig").splitlines()]


def inputs():
    views = {}
    for part in sorted(D.glob("shard??.jsonl")):
        meta = json.loads(part.with_suffix(".json").read_text(encoding="utf-8"))
        items = sealed(part, meta["sha256"])
        assert len(items) == meta["rows"]
        for item in items:
            assert item["qid"] not in views
            views[item["qid"]] = item["views"]
    seal = json.loads((ROUTING / "graph_manifest.json").read_text(encoding="utf-8"))
    graphs = {x["qid"]: x for x in sealed(ROUTING / "graphs.jsonl", seal["graphs_sha256"])}
    with (D / "cases.csv").open(encoding="utf-8-sig", newline="") as file:
        rows = [r for r in csv.DictReader(file) if r["model"] == "tree"]
    index = {(r["qid"], r["arm"]): r for r in rows}
    assert len(views) == 134 and views.keys() == graphs.keys()
    assert len(rows) == len(index) == 4 * len(views)
    assert len({r["group"] for r in rows}) == 124
    return views, graphs, index


def neighbors(graph, gold):
    # Restrict to original candidates. Ignore links based on phrase reuse alone.
    adjacent = set()
    for edge in graph["edges"]:
        ends = {edge["source"], edge["target"]}
        if gold in ends and ends.issubset(graph["order"]) and set(edge["evidence"]) - {"phrase_reuse"}:
            adjacent.update(ends - {gold})
    return adjacent


def audit():
    views, graphs, index = inputs()
    columns = ["arm", "kept", "tree_C", "second", "lower", "tree_B", "mean_B",
               "wrong_inside", "wrong_outside_only", "wrong_none",
               "right_inside", "right_outside_only", "right_none"]
    print(",".join(columns))
    for arm in ARMS:
        counts = Counter()
        for qid, data in views.items():
            g = index[qid, "hybrid"]["gold"]
            full, view = data["full"], data[arm]
            keys, keep = full["order"], view["order"]
            assert graphs[qid]["order"] == keys and g in keys
            assert keep == [i for i in keys if i in keep]
            base = dict(zip(keys, full["tree"]["logits"], strict=True))
            native = dict(zip(keys, full["native"]["logits"], strict=True))
            current = dict(zip(keep, view["tree"]["logits"], strict=True))
            average = {k: (base[k] + native[k]) / 2 for k in keep}
            order = sorted(keep, key=current.get, reverse=True)
            assert len(set(current.values())) == len(keep)
            b, c = max(keep, key=base.get), order[0]
            assert c == view["tree"]["choice"]
            if arm != "full":
                row = index[qid, arm]
                assert row["gold"] == g and row["order"].split() == keep
                assert (row["a"], row["b"], row["c"]) == (max(keys, key=base.get), b, c)
                assert (g in keep) == bool(int(row["gold_retained"]))
            counts["tree_B"] += b == g
            counts["mean_B"] += max(keep, key=average.get) == g
            if g not in keep:
                continue
            counts["kept"] += 1
            rank = order.index(g) + 1
            counts["tree_C" if rank == 1 else "second" if rank == 2 else "lower"] += 1
            adj = neighbors(graphs[qid], g)
            location = "inside" if adj.intersection(keep) else "outside_only" if adj else "none"
            counts[("right_" if rank == 1 else "wrong_") + location] += 1
        assert counts["kept"] == counts["tree_C"] + counts["second"] + counts["lower"]
        print(",".join([arm] + [str(counts[key]) for key in columns[1:]]))
    example = views["ww-algorithm_generated-0048"]["hybrid"]
    print("AG-0048 Hybrid tree C", dict(zip(example["order"], example["tree"]["logits"], strict=True)))


if __name__ == "__main__":
    audit()
