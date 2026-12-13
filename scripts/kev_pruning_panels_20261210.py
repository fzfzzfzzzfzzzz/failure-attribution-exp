"""Build answer-blind, size-matched final menus from frozen Who&When dependency paths."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "results/kev_scale_stability_20261203"
STUDY = ROOT / "results/kev_pruning_20261210"
RANDOM_SEED = "who-pruning-20261210-v1"


def rows(path):
    with path.open(encoding="utf8") as stream:
        yield from map(json.loads, stream)


def save(path, data):
    with path.open("w", encoding="utf8", newline="\n") as stream:
        for row in data:
            print(json.dumps(row, ensure_ascii=False, separators=(",", ":")), file=stream)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=STUDY)
    parser.add_argument("--macnet", action="store_true", help="Apply the same rules to the frozen MacNet panel")
    args = parser.parse_args()
    study = args.study / "macnet" if args.macnet else args.study
    source = study if args.macnet else ARCHIVE
    dataset = "Who&When-Pro MacNet" if args.macnet else "Who&When"
    manifest_file = "protocol.json" if args.macnet else "manifest.json"
    questions_path = source / "questions.jsonl"
    baseline_path = source / "kev4/predictions.jsonl"
    endpoints_path = study / "routing/endpoints.jsonl"
    assert sha(questions_path) == json.loads((source / manifest_file).read_bytes())["questions_sha256"]
    assert sha(baseline_path) == json.loads((source / "kev4/complete.json").read_bytes())["predictions_sha256"]
    questions = {q["qid"]: q for q in rows(questions_path) if q["dataset"] == dataset}
    endpoints = {r["qid"]: r for r in rows(endpoints_path)}
    assert set(questions) == set(endpoints) and len(questions) == (175 if args.macnet else 134)
    full_orders = {qid: [c["id"] for c in q["candidates"]] for qid, q in questions.items()}
    baseline = {r["qid"]: r for r in rows(baseline_path) if r["qid"] in questions
                and r["order"] == full_orders[r["qid"]] and r["dataset"] == dataset}
    panels, queries = [], []
    for qid, q in questions.items():
        full = full_orders[qid]
        score = dict(zip(full, baseline[qid]["logits"], strict=True))
        rank = sorted(full, key=score.get, reverse=True)
        dep = endpoints[qid]["order"]
        k = len(dep)
        assert 1 <= k <= 3 and all(s in full for s in dep)
        def random_key(s):
            return hashlib.sha256(f"{RANDOM_SEED}|{qid}|{s}".encode()).digest()
        menus = {"dependency": dep, "topk": rank[:k], "random": sorted(full, key=random_key)[:k],
                 "drop_lowest": rank[:-1]}
        views = [{"arm": "original", "index": 0, "order": full}]
        for arm, ids in menus.items():
            order = [s for s in full if s in ids]
            assert len(order) == len(ids)
            panels.append(dict(dataset=q["dataset"], qid=qid, group=q["group"], model="Kev-4B",
                               original_order=full, arm=arm, order=order))
            if len(order) > 1 and not any(v["order"] == order for v in views):
                views.append(dict(arm=arm, index=len(views), order=order))
        queries.append(dict(q, views=views))
    save(study / "panels.jsonl", panels)
    save(study / "final_queries.jsonl", queries)
    manifest = dict(seed=RANDOM_SEED, panels_sha256=sha(study / "panels.jsonl"),
                    queries_sha256=sha(study / "final_queries.jsonl"), endpoints_sha256=sha(endpoints_path),
                    original_questions_sha256=sha(questions_path), historical_predictions_sha256=sha(baseline_path),
                    traces=len(queries), arms=len(panels), menus=sum(len(q["views"]) for q in queries),
                    endpoint_sizes=dict(Counter(len(r["order"]) for r in endpoints.values())))
    (study / "panels_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf8")
    if args.macnet:
        labels = [dict(dataset=dataset, qid=r["trace_id"], gold=r["gold_step_ids"])
                  for r in rows(ROOT / "data/private_labels/labels.jsonl") if r["trace_id"] in questions]
        assert len(labels) == len(questions)
        save(study / "analysis_labels.jsonl", labels)
    print(manifest)


if __name__ == "__main__":
    main()
