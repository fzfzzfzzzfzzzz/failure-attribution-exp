"""Freeze and score the four-choice MacNet transfer panel for single-candidate pruning."""
import argparse
from collections import defaultdict
import csv
import hashlib
from itertools import combinations
import json
from pathlib import Path
import random
import sys


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/kev_pruning_20261210/macnet"
AUDIT = ROOT / "results/p3_formal_v1/input_audit.jsonl"
SPLIT = ROOT / "data/splits/framework_holdout.json"
PUBLIC = ROOT / "data/processed/p3_formal_v1/framework_holdout"
SEED = "kev-pruning-MacNet-transfer-20261210"


def records(path):
    with path.open(encoding="utf8") as f:
        return [json.loads(line) for line in f]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def keyed(*parts):
    return digest(json.dumps([SEED, *parts], separators=(",", ":")).encode())


def frozen(path, data):
    if path.exists() and path.read_bytes() != data:
        raise ValueError(f"Frozen file differs: {path}")
    if not path.exists():
        path.write_bytes(data)
    return digest(data)


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    audit = [r for r in records(AUDIT) if r["split"] == "framework_holdout"]
    assert {r["trace_id"] for r in audit} == set(json.loads(SPLIT.read_bytes()))
    eligible = [r for r in audit if r["subset"] == "macnet" and not r["truncated"]]
    groups = defaultdict(list)
    for r in eligible:
        assert r["input_tokens"] == r["full_input_tokens"] <= 8192 and r["candidate_count"] == 4
        groups[r["group_id"]].append(r)
    selected = [min(items, key=lambda r: keyed("trace", r["trace_id"])) for items in groups.values()]
    questions = []
    for r in sorted(selected, key=lambda r: r["trace_id"]):
        qid = r["trace_id"]
        request = json.loads((PUBLIC / (qid + ".json")).read_bytes())
        assert digest(json.dumps(request, ensure_ascii=False).encode()) == r["request_sha256"]
        question = request["questions"]["decisive_step"]
        options = question["criteria"]
        ids = list(options)
        assert ids == r["candidate_order"]
        views = [dict(arm="original", index=0, order=ids)]
        for i, removed in enumerate(ids):
            views.append(dict(arm="single", index=i, order=[sid for sid in ids if sid != removed]))
        questions.append(dict(dataset="Who&When-Pro MacNet", qid=qid, group=r["group_id"], wave="transfer",
                              evidence=request["state"], instruction=question["instructions"],
                              question_id="decisive_step", candidates=[dict(id=k, text=v) for k, v in options.items()],
                              source_request_sha256=r["request_sha256"], views=views))
    sha = frozen(OUT / "questions.jsonl", b"".join(
        (json.dumps(q, ensure_ascii=False, separators=(",", ":")) + "\n").encode() for q in questions))
    manifest = dict(seed=SEED, split_sha256=digest(SPLIT.read_bytes()), questions_sha256=sha,
                    split_size=len(audit), macnet=sum(r["subset"] == "macnet" for r in audit),
                    full_8k=len(eligible), unique_groups=len(questions), planned_menus=5*len(questions),
                    protocol="One fixed-hash trace per MacNet task group with a complete, uncompressed prompt. "
                             "Use KEV-4B on the original four candidates and all four single deletions. "
                             "Primary rule removes lowest original logit (tie broken in chronological order). "
                             "Compare with uniform random deletion, averaged exactly over all four choices. "
                             "A = full winner; B = original logits restricted to survivors; C = rescore survivors. "
                             "Use official acceptable step IDs. Sample task groups with replacement for paired CIs. "
                             "MacNet held out from main tasks, previously evaluated on other models or protocols.")
    frozen(OUT / "protocol.json", (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode())
    print(json.dumps(manifest))


def prepare_pairs():
    protocol = json.loads((OUT / "protocol.json").read_bytes())
    original = OUT / "questions.jsonl"
    assert digest(original.read_bytes()) == protocol["questions_sha256"]
    questions = records(original)
    for q in questions:
        order = q["views"][0]["order"]
        q["views"] = [dict(arm="pair", index=i, order=list(pair)) for i, pair in enumerate(combinations(order, 2))]
        assert len(q["views"]) == 6
    sha = frozen(OUT / "pair_questions.jsonl", b"".join(
        (json.dumps(q, ensure_ascii=False, separators=(",", ":"))+"\n").encode() for q in questions))
    plan = dict(questions_sha256=sha, original_sha256=protocol["questions_sha256"], num_questions=len(questions),
                requested_menus=6*len(questions), protocol="Follow-up after original Who&When and MacNet single "
                "deletion results. Run all six 2-of-4 subsets for every frozen trace. Use chronological ordering, "
                "the same evidence, instruction, original candidate descriptions, and the released KEV-4B.")
    frozen(OUT / "pair_protocol.json", (json.dumps(plan, indent=2)+"\n").encode())
    print(json.dumps(plan))


def audit_overlap():
    sys.path.insert(0, str(ROOT / "src"))
    from fa_exp.data.prepare import normalize_query, shingle_set
    qids = {q["qid"] for q in records(OUT / "questions.jsonl")}
    selected, original = {}, {}
    with (ROOT / "data/processed/traces.jsonl").open(encoding="utf8") as f:
        for line in f:
            t = json.loads(line)
            if t["dataset"] == "who_when":
                original[t["trace_id"]] = t["task_query"]
            elif t["trace_id"] in qids:
                selected[t["trace_id"]] = t["task_query"]
    assert len(original) == 184 and set(selected) == qids
    orig_words = {tid: shingle_set(s) for tid, s in original.items()}
    exact = set(map(normalize_query, original.values())) & set(map(normalize_query, selected.values()))
    max_jaccard = -1
    nearest = []
    for tid, s in selected.items():
        words = shingle_set(s)
        for other, other_words in orig_words.items():
            union = len(words | other_words)
            sim = len(words & other_words) / max(union, 1)
            if sim > max_jaccard:
                max_jaccard = sim
                nearest = [tid, other]
    summary = dict(original=len(original), macnet=len(selected), comparisons=len(selected)*len(original),
                   norm_exact_duplicates=len(exact), max_five_word_jaccard=max_jaccard,
                   highest_pair=nearest, threshold=0.85)
    frozen(OUT / "overlap.json", (json.dumps(summary, indent=2)+"\n").encode())
    assert not exact and max_jaccard < 0.85
    print(json.dumps(summary))


def score(predictions):
    protocol = json.loads((OUT / "protocol.json").read_bytes())
    assert digest((OUT / "questions.jsonl").read_bytes()) == protocol["questions_sha256"]
    questions = records(OUT / "questions.jsonl")
    labels = {r["trace_id"]: set(r["gold_step_ids"]) for r in records(ROOT / "data/private_labels/labels.jsonl")}
    rows = records(predictions)
    lookup = {(r["qid"], tuple(r["order"])): r for r in rows}
    assert len(rows) == len(lookup) == protocol["planned_menus"]
    expected = {(q["qid"], tuple(v["order"])) for q in questions for v in q["views"]}
    assert set(lookup) == expected
    paired = []
    for q in questions:
        qid = q["qid"]
        original = q["views"][0]["order"]
        scores = lookup[qid, tuple(original)]["logits"]
        gold = labels[qid]
        assert gold and gold <= set(original)
        a = original[scores.index(max(scores))]
        lowest = original[scores.index(min(scores))]
        for view in q["views"][1:]:
            order = view["order"]
            (removed,) = set(original) - set(order)
            b = max(order, key=lambda sid: scores[original.index(sid)])
            result = lookup[qid, tuple(order)]
            c = order[result["logits"].index(max(result["logits"]))]
            assert c == result["prediction"] and a == lookup[qid, tuple(original)]["prediction"]
            assert result["physical_batch"] == lookup[qid, tuple(original)]["physical_batch"] == 1
            assert result["model"] == "Kev-4B"
            assert all(0 < row["tokens"] <= 8192 for row in (lookup[qid, tuple(original)], result))
            paired.append(dict(qid=qid, group=q["group"], removed=removed, removed_gold=int(removed in gold),
                               lowest=int(removed == lowest),
                               tied_lowest=int(scores.count(min(scores)) > 1), gold_retained=int(bool(gold.intersection(order))),
                               original_retained=int(a in order), a=a, b=b, c=c, a_hit=int(a in gold),
                               b_hit=int(b in gold), c_hit=int(c in gold)))
    with (OUT / "paired.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(paired[0]))
        writer.writeheader()
        writer.writerows(paired)
    rng = random.Random(42)
    n = len(questions)
    samples = [rng.choices(range(n), k=n) for _ in range(10000)]
    summary = {}
    for rule, panel in (("remove_lowest", [r for r in paired if r["lowest"]]), ("uniform_single", paired)):
        groups = defaultdict(list)
        for r in panel:
            groups[r["group"]].append(r)
        assert len(groups) == n
        stats = dict(groups=n, comparisons=len(panel), retained=sum(r["gold_retained"] for r in panel),
                     a_correct=sum(r["a_hit"] for r in panel), b_correct=sum(r["b_hit"] for r in panel),
                     c_correct=sum(r["c_hit"] for r in panel), transitions={})
        protected = [r for r in panel if r["original_retained"] and r["gold_retained"]]
        stats["protected"] = dict(comparisons=len(protected), original_correct=sum(r["a_hit"] for r in protected),
                                  harm=sum(r["a_hit"] and not r["c_hit"] for r in protected),
                                  rescue=sum(not r["a_hit"] and r["c_hit"] for r in protected),
                                  wrong_switch=sum(not r["a_hit"] and not r["c_hit"] and r["a"] != r["c"]
                                                   for r in protected),
                                  harmed_groups=len({r["group"] for r in protected if r["a_hit"] and not r["c_hit"]}))
        non_gold = [r for r in protected if not r["removed_gold"]]
        stats["original_preserved_non_gold_deletion"] = dict(comparisons=len(non_gold),
            original_correct=sum(r["a_hit"] for r in non_gold),
            harmed=sum(r["a_hit"] and not r["c_hit"] for r in non_gold),
            rescued=sum(not r["a_hit"] and r["c_hit"] for r in non_gold),
            harmed_traces=len({r["qid"] for r in non_gold if r["a_hit"] and not r["c_hit"]}))
        for before, after in (("a", "b"), ("b", "c"), ("a", "c")):
            x, y = before+"_hit", after+"_hit"
            changes = [sum(r[y]-r[x] for r in items)/len(items) for items in groups.values()]
            boot = sorted(100*sum(changes[i] for i in sample)/n for sample in samples)
            stats["transitions"][before+after] = dict(harm=sum(r[x] and not r[y] for r in panel),
                rescue=sum(r[y] and not r[x] for r in panel), wrong_switch=sum(not r[x] and not r[y] and
                r[before] != r[after] for r in panel), diff_pp=100*sum(changes)/n, ci95_pp=[boot[249], boot[9749]])
        summary[rule] = stats
    summary["predictions_sha256"] = digest(predictions.read_bytes())
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf8")
    print(json.dumps(summary))


def audit_scores(predictions):
    folder = predictions.parent
    complete = json.loads((folder / "complete.json").read_bytes())
    setup = json.loads((folder / "setup.json").read_bytes())
    for filename, field in (("predictions.jsonl", "predictions_sha256"), ("timings.jsonl", "timings_sha256")):
        assert digest((folder / filename).read_bytes()) == complete[field]
    published = json.loads((ROOT / "results/kev_scale_stability_20261203/kev4/setup.json").read_bytes())
    identity = setup["shards"][0]["identity"]
    for field in ("model", "revision", "release_files", "base_revision", "merged", "attention",
                  "temperature", "precision", "head_dtype", "native_sources", "transformers", "peft", "torch"):
        assert identity[field] == published["shards"][0]["identity"][field]
    assert setup["runner_sha256"] == published["runner_sha256"]
    scores = {}
    for p in records(predictions):
        assert p["model"] == identity["model"]
        mapping = dict(zip(p["order"], p["logits"], strict=True))
        assert max(mapping, key=mapping.get) == p["prediction"]
        scores[p["qid"], tuple(p["order"])] = p
    timings = records(folder / "timings.jsonl")
    for r in timings:
        pred = scores[r["qid"], tuple(r["order"])]
        assert pred["logits"] == r["logits"] and pred["input_ids_sha256"] == r["input_ids_sha256"]
    baseline = {b["trace_id"]: b for b in records(
        ROOT / "results/p3_formal_v1/evaluation/zs_unmerged/framework_holdout/predictions.jsonl")}
    mismatched_baseline = []
    questions = records(OUT / "questions.jsonl")
    for q in questions:
        hist = baseline[q["qid"]]
        full = scores[q["qid"], tuple(hist["candidate_order"])]
        assert hist["public_request_sha256"] == q["source_request_sha256"]
        if hist["pred_step_id"] != full["prediction"]:
            mismatched_baseline.append(q["qid"])
    audited = dict(questions=len(questions), full_baseline_choice_differences=mismatched_baseline,
                   same_logits_replays=len(timings), predictions_sha256=complete["predictions_sha256"],
                   observed_menus=len(scores), published_release=identity["revision"], runner_sha256=setup["runner_sha256"])
    (OUT / "audit.json").write_text(json.dumps(audited, indent=2)+"\n", encoding="utf8")
    print(json.dumps(audited))


def audit_pairs():
    folder = OUT / "pairs-out"
    complete = json.loads((folder / "complete.json").read_bytes())
    setup = json.loads((folder / "setup.json").read_bytes())
    baseline = json.loads((OUT / "kev4/setup.json").read_bytes())["shards"][0]["identity"]
    plan = json.loads((OUT / "pair_protocol.json").read_bytes())
    assert complete["questions_sha256"] == digest((OUT / "pair_questions.jsonl").read_bytes()) == plan["questions_sha256"]
    for field in ("model", "revision", "release_files", "base_revision", "native_sources", "merged", "attention",
                  "temperature", "precision", "head_dtype", "transformers", "peft", "torch"):
        for shard in setup["shards"]:
            assert shard["identity"][field] == baseline[field]
    expected = {(q["qid"], tuple(view["order"])) for q in records(OUT / "pair_questions.jsonl") for view in q["views"]}
    observed = {}
    for r in records(folder / "predictions.jsonl"):
        key = r["qid"], tuple(r["order"])
        assert key not in observed and len(r["order"]) == len(r["logits"]) == 2
        assert r["physical_batch"] == 1 and 0 < r["tokens"] <= 8192
        assert r["order"][r["logits"].index(max(r["logits"]))] == r["prediction"]
        observed[key] = r
    assert set(observed) == expected and len(expected) == plan["requested_menus"]
    for filename, field in (("predictions.jsonl", "predictions_sha256"), ("timings.jsonl", "timings_sha256")):
        assert digest((folder / filename).read_bytes()) == complete[field]
    replay = records(folder / "timings.jsonl")
    for r in replay:
        pred = observed[r["qid"], tuple(r["order"])]
        assert r["logits"] == pred["logits"] and r["input_ids_sha256"] == pred["input_ids_sha256"]
    result = dict(questions=complete["questions"], menus=len(expected), exact_timing_replays=len(replay),
                  predictions_sha256=complete["predictions_sha256"], host_shards=[
                      [s["identity"]["host"], s["shard"]] for s in setup["shards"]])
    (OUT / "pair_audit.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf8")
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "prepare-pairs", "overlap", "score", "audit", "audit-pairs"])
    parser.add_argument("--predictions", type=Path, default=OUT / "kev4/predictions.jsonl")
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare()
    elif args.mode == "prepare-pairs":
        prepare_pairs()
    elif args.mode == "overlap":
        audit_overlap()
    elif args.mode == "audit":
        audit_scores(args.predictions)
    elif args.mode == "audit-pairs":
        audit_pairs()
    else:
        score(args.predictions)
