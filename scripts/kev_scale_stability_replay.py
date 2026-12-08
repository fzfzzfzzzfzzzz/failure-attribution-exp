"""Replay the historical two-stage Kev reader and compare it with the whole-sequence anchor."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path


def read(path):
    return [json.loads(row) for row in Path(path).read_bytes().splitlines()]


def checksum(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def legacy(args):
    from choice_response_models import open_model

    if checksum(args.questions) != args.sha256:
        raise ValueError("Anchor file changed")
    qs = read(args.questions)
    assert len(qs) == 32 and len({q["qid"] for q in qs}) == 32
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pending = args.output.with_suffix(".partial.jsonl")
    if args.output.exists():
        raise FileExistsError(args.output)
    with open_model("native", gpu=args.gpu, root=Path.cwd()) as model:
        with pending.open("w", encoding="utf-8") as f:
            for q in qs:
                candidates = {c["id"]:c["text"] for c in q["candidates"]}
                orders = dict.fromkeys(tuple(v["order"]) for v in q["views"] if v["arm"] != "reverse")
                assert len(orders) == 21
                for order in orders:
                    menu = {k:candidates[k] for k in order}
                    item = dict(state=q["evidence"], instructions=q["instruction"], question_id=q["question_id"])
                    scores, enc = model.native(item, menu)
                    assert list(scores) == list(order) and all(map(math.isfinite, scores.values()))
                    raw = json.dumps(enc["ids"], separators=(",", ":")).encode()
                    row = dict(dataset=q["dataset"], qid=q["qid"], order=order, logits=list(scores.values()),
                               prediction=max(scores, key=scores.get), tokens=len(enc["ids"]),
                               input_ids_sha256=hashlib.sha256(raw).hexdigest())
                    f.write(json.dumps(row, allow_nan=False) + "\n")
                f.flush()
        pending.replace(args.output)


def verify(args):
    qs = read(args.questions)
    selected = {q["qid"] for q in qs}
    reference = {}
    archive = args.archive
    for r in read(archive):
        if r["qid"] in selected:
            for arm in ("original", "reorder", "single", "double", "pair"):
                for v in ([r[arm]] if arm == "original" else r[arm]):
                    reference[r["qid"], tuple(v["order"])] = arm, v
    assert len(selected) == 32 and len(reference) == 32*21
    checks = {}
    for label, path in (("historical_reader", args.legacy), ("full_sequence", args.full)):
        rows = read(path)
        indexed = {(r["qid"], tuple(r["order"])): r for r in rows}
        assert len(indexed) == len(rows) and reference.keys() <= indexed.keys()
        counts, matches = Counter(), Counter()
        diffs, disagreements = [], []
        for (qid, order), (arm, v) in reference.items():
            r = indexed[qid, order]
            assert list(order) == r["order"] and r["tokens"] == v["tokens"]
            assert r["input_ids_sha256"] == v["input_ids_sha256"]
            assert len(v["logits"]) == len(r["logits"]) == len(order)
            old = order[v["logits"].index(max(v["logits"]))]
            assert r["prediction"] == order[r["logits"].index(max(r["logits"]))]
            gap = max(abs(x-y) for x,y in zip(v["logits"], r["logits"]))
            diffs.append(gap)
            counts[arm] += 1
            matches[arm] += old == r["prediction"]
            if old != r["prediction"]:
                disagreements.append(dict(qid=qid, arm=arm, order=order, archived=old, current=r["prediction"],
                                          archived_logits=v["logits"], current_logits=r["logits"]))
        checks[label] = dict(rows=len(diffs), by_arm=counts, matching_top1=matches,
                             total_matching=sum(matches.values()), exact_logits=sum(d == 0 for d in diffs),
                             max_abs_logit_delta=max(diffs), disagreements=disagreements,
                             raw_sha256=checksum(path))
        if label == "full_sequence":
            by_arm = {}
            for q in qs:
                qid = q["qid"]
                order = tuple(c["id"] for c in q["candidates"])
                base_scores = reference[qid, order][1]["logits"]
                old_base = order[base_scores.index(max(base_scores))]
                new_base = indexed[qid, order]["prediction"]
                for v in q["views"]:
                    if v["arm"] == "original":
                        continue
                    sub = tuple(v["order"])
                    stat = by_arm.setdefault(v["arm"], Counter())
                    if old_base not in sub or new_base not in sub:
                        continue
                    scores = reference[qid, sub][1]["logits"]
                    old_flip = sub[scores.index(max(scores))] != old_base
                    new_flip = indexed[qid, sub]["prediction"] != new_base
                    stat["common_eligible_menus"] += 1
                    stat["archived_flips"] += old_flip
                    stat["full_sequence_flips"] += new_flip
                    stat["different_flip_verdicts"] += old_flip != new_flip
            checks[label]["stability_on_common_eligible_menus"] = by_arm
    if checks["historical_reader"]["total_matching"] != len(reference):
        raise ValueError("Historical reader failed to reproduce its archived decisions")
    obj = dict(questions=len(qs), public_sha256=checksum(args.questions), archive_sha256=checksum(archive),
               archive_menus=len(reference), inputs_identical=True, checks=checks)
    args.output.write_text(json.dumps(obj, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    print({k:(v["total_matching"],v["rows"],v["max_abs_logit_delta"]) for k,v in checks.items()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    subs = cli.add_subparsers(dest="action", required=True)
    for parser in (subs.add_parser("legacy"), subs.add_parser("verify")):
        parser.add_argument("--questions", required=True, type=Path)
        parser.add_argument("--output", required=True, type=Path)
    subs.choices["legacy"].add_argument("--gpu", required=True, type=int)
    subs.choices["legacy"].add_argument("--sha256", required=True)
    for name in ("archive", "full", "legacy"):
        subs.choices["verify"].add_argument("--"+name, required=True, type=Path)
    args = cli.parse_args()
    (legacy if args.action == "legacy" else verify)(args)
