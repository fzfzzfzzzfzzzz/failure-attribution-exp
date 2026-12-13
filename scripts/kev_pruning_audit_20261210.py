"""Check the KEV endpoint results against archived logits and the original fallback rule."""

from collections import Counter
import csv
import itertools
import json
from pathlib import Path

from kev_pruning_panels_20261210 import ARCHIVE, STUDY, rows, sha
from kev_pruning_score_20261210 import bootstrap


def index(path):
    return {(r["qid"], tuple(r["order"])): r for r in rows(path) if r["dataset"] == "Who&When"}


def parity(ref, measured):
    common = ref.keys() & measured.keys()
    assert all(ref[k]["input_ids_sha256"] == measured[k]["input_ids_sha256"] for k in common)
    return dict(menus=len(common), identical_winners=sum(ref[k]["prediction"] == measured[k]["prediction"] for k in common),
                identical_logits=sum(ref[k]["logits"] == measured[k]["logits"] for k in common))


def audit_macnet():
    directory = STUDY / "macnet"
    predictions = {}
    for source in ("kev4", "pairs-out"):
        raw = directory / source / "predictions.jsonl"
        assert sha(raw) == json.loads((raw.parent / "complete.json").read_bytes())["predictions_sha256"]
        for r in rows(raw):
            predictions[r["qid"], tuple(r["order"])] = r
    traces = {r["qid"]: r for r in rows(directory / "routing/endpoints.jsonl")}
    results = []
    with (directory / "analysis/paired.csv").open(encoding="utf8") as stream:
        for row in csv.DictReader(stream):
            if row["arm"] != "dependency":
                continue
            qid = row["qid"]
            tr = traces[qid]
            order = tuple(json.loads(row["original_order"]))
            gold = set(json.loads(row["gold"]))
            full = predictions[qid, order]
            assert not tr["no_movement"] and len(gold) in (1, 2)
            scores = dict(zip(order, full["logits"], strict=True))
            sub = list(itertools.combinations(order, len(tr["order"])))
            mask_correct = sum(max(menu, key=scores.get) in gold for menu in sub)
            rescore_correct = sum((menu[0] if len(menu) == 1 else predictions[qid, menu]["prediction"])
                                  in gold for menu in sub)
            results.append(dict(group=row["group"], k=len(tr["order"]), qid=qid, a=full["prediction"] in gold,
                                covered=sum(bool(set(menu) & gold) for menu in sub) / len(sub),
                                b=mask_correct / len(sub), c=rescore_correct / len(sub)))
    assert len(results) == len(traces) == 175
    estimate = bootstrap(results)
    out = dict(traces=len(results), expected_percent={k:sum(t[k] for t in results)*100/len(results)
               for k in ("covered", "a", "b", "c")}, uniform_rescoring_effect_pp=estimate([r["c"]-r["b"] for r in results]))
    (directory / "analysis/random_exact.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf8")
    print(json.dumps(out, indent=2))


def main():
    archive_path = ARCHIVE / "kev4/predictions.jsonl"
    final_path = STUDY / "final-out/predictions.jsonl"
    route_path = STUDY / "route-out/predictions.jsonl"
    archive, fresh, route = (index(p) for p in (archive_path, final_path, route_path))
    traces = {r["qid"]: r for r in rows(STUDY / "routing/endpoints.jsonl")}
    with (STUDY / "analysis/paired.csv").open(encoding="utf8") as stream:
        dep = [r for r in csv.DictReader(stream) if r["arm"] == "dependency"]
    assert len(dep) == len(traces) == 134
    orig, fallback, fallback_changes = {}, Counter(), []
    coverage = Counter()
    exact_random_gold = exact_random_mask = 0.
    for r in dep:
        qid = r["qid"]
        full = tuple(json.loads(r["original_order"]))
        key = qid, full
        orig[key] = fresh[key]
        tr = traces[qid]
        gold = set(json.loads(r["gold"]))
        assert r["a"] == archive[key]["prediction"] == fresh[key]["prediction"]
        assert tr["order"] == json.loads(r["order"])
        assert tuple(tr["seeds"]) == tuple(sorted(full, key=dict(zip(full, fresh[key]["logits"])).get, reverse=True)[:3])
        old = r["a"] if tr["no_movement"] else r["c"]
        fallback["correct"] += old in gold
        fallback["gain"] += old in gold and r["a"] not in gold
        fallback["harm"] += old not in gold and r["a"] in gold
        fallback["fallback_applied"] += tr["no_movement"]
        if old != r["c"]:
            fallback_changes.append(qid)
        pools = [set(tr["seeds"]), {s for b in tr["branches"] for s in b["path"]}, set(tr["order"])]
        seed, visit, end = [bool(gold & pool) for pool in pools]
        for name, flag in zip(("seeds", "visited", "endpoints", "added_vs_seeds", "lost_vs_seeds"),
                              (seed, visit, end, end and not seed, seed and not end)):
            coverage[name] += flag
        scores = dict(zip(full, fresh[key]["logits"], strict=True))
        subsets = list(itertools.combinations(full, len(tr["order"])))
        exact_random_gold += sum(bool(set(menu) & gold) for menu in subsets) / len(subsets)
        exact_random_mask += sum(max(menu, key=scores.get) in gold for menu in subsets) / len(subsets)
    output = dict(full_parity=parity(archive, orig), archived_overlap=parity(archive, fresh),
                  routing_overlap=parity(route, fresh), legacy_fallback=dict(fallback),
                  fallback_vs_rescore_changed=fallback_changes, route_coverage=dict(coverage),
                  uniform_random_expected_counts=dict(gold=exact_random_gold, masked_correct=exact_random_mask),
                  raw_sha256={p.parent.name:sha(p) for p in (archive_path, final_path, route_path)})
    dest = STUDY / "analysis/audit.json"
    dest.write_text(json.dumps(output, indent=2) + "\n", encoding="utf8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--macnet", action="store_true")
    if parser.parse_args().macnet:
        audit_macnet()
    else:
        main()
