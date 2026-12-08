"""Select discordant math items before scoring, join blinded solutions, and evaluate matched query costs."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.special import softmax

from kev4b_complement_cycles import PREVIOUS, STUDY, estimate, labels, stored_json
from kev4b_signal_design import dump, frozen, read, rowkey
from kev4b_three_design import sha


OUT = STUDY / "review"
ARMS = ("original", "direct_A", "direct_B", "direct_AB", "base", "wins_AB", "expected_AB")
CONTRASTS = (("direct_A", "original"), ("direct_B", "original"), ("direct_AB", "original"),
             ("direct_AB", "direct_A"), ("direct_AB", "direct_B"), ("wins_AB", "base"),
             ("wins_AB", "expected_AB"))


def indexed(path):
    rows = read(path)
    table = {rowkey(q): q for q in rows}
    assert len(table) == len(rows)
    return table


def choose():
    predictions = read(STUDY / "model/blind.jsonl")
    inputs = indexed(PREVIOUS / "inputs.jsonl")
    reviews = {q["qid"] for q in read(PREVIOUS / "math_review/adjudicated.jsonl")}
    pending, decisions = [], []
    for q in predictions:
        if q["dataset"] != "AQuA-RAT":
            continue
        winners = {a: q["pool"][np.argmax(q["probs"][a])] for a in ARMS}
        if len(set(winners.values())) > 1:
            decisions.append({"qid": q["qid"], "split": q["split"], "winners": winners})
            if q["qid"] not in reviews:
                src = inputs[rowkey(q)]
                pending.append({k: src[k] for k in ("qid", "evidence", "candidates")})
    frozen(OUT / "discordant.jsonl", dump(decisions))
    frozen(OUT / "questions.jsonl", dump(pending))
    stored_json(OUT / "selection.json", {"input_predictions": sha(STUDY / "model/blind.jsonl"),
                "decisions": sha(OUT / "discordant.jsonl"), "review_prompts": sha(OUT / "questions.jsonl"),
                "total_discordant": len(decisions), "additional": len(pending)})
    print("Discordant", len(decisions), "new questions to review", len(pending))


def score():
    selection = json.loads((OUT / "selection.json").read_bytes())
    assert selection["decisions"] == sha(OUT / "discordant.jsonl")
    assert selection["input_predictions"] == sha(STUDY / "model/blind.jsonl")
    old = {q["qid"]: q for q in read(PREVIOUS / "math_review/adjudicated.jsonl")}
    new = read(OUT / "solutions.jsonl")
    assert {x["qid"] for x in new} == {x["qid"] for x in read(OUT / "questions.jsonl")}
    assert len(new) == selection["additional"] and all(x["qid"] not in old for x in new)
    reviews = old | {x["qid"]: x for x in new}
    keys = labels(PREVIOUS / "labels.jsonl")
    rows = []
    for q in read(OUT / "discordant.jsonl"):
        v = reviews[q["qid"]]
        assert v["reason"].strip() and ((v["status"] == "unique" and v["answer"] in list("ABCDE")) or
                (v["status"] in ("invalid", "ambiguous", "unresolved") and v["answer"] is None))
        rows.append(dict(**q, status=v["status"], answer=v["answer"], reason=v["reason"],
                         official="ABCDE"[keys["AQuA-RAT", q["qid"]]], prior_review=q["qid"] in old))
    frozen(OUT / "adjudicated.jsonl", dump(rows))
    summary = {}
    for split in ("main", "external"):
        qs = [q for q in rows if (q["split"] == "external") == (split == "external")]
        result = {"reviewed": len(qs), "status": dict(Counter(q["status"] for q in qs)), "contrasts": {}}
        for method, ref in CONTRASTS:
            changes = [q for q in qs if q["winners"][method] != q["winners"][ref]]
            unique = [q for q in changes if q["status"] == "unique"]
            def outcome(items, field):
                rescues = sum(q["winners"][method] == q[field] for q in items)
                harms = sum(q["winners"][ref] == q[field] for q in items)
                return {"rescues": rescues, "harms": harms, "net": rescues - harms}
            measured = outcome(unique, "answer")
            uncertain = sum(q["status"] in ("ambiguous", "unresolved") or q["qid"] == "train:22956" for q in changes)
            result["contrasts"][f"{method} minus {ref}"] = {"n_changed": len(changes), "n_unique": len(unique),
                "official": outcome(changes, "official"), "unique_only": measured,
                "ambiguous_including_22956": uncertain,
                "net_bounds": [measured["net"] - uncertain, measured["net"] + uncertain]}
        summary[split] = result
    stored_json(OUT / "summary.json", summary)


def budget():
    pred = indexed(STUDY / "model/blind.jsonl")
    controls = indexed(STUDY / "cycles/blind.jsonl")
    ts = json.loads((STUDY / "cycles/temperatures.json").read_bytes())
    keys = labels(PREVIOUS / "labels.jsonl")
    assert pred.keys() == controls.keys() == keys.keys()
    summary = {}
    for ds in ts:
        summary[ds] = {}
        for part in ("main", "external", "confirm", "reserve"):
            rows = [q for q in pred.values() if q["dataset"] == ds and (q["split"] == part or
                    (part == "main" and q["split"] in ("confirm", "reserve")))]
            if not rows:
                continue
            rng = np.random.default_rng(202612025)
            splits = np.array([q["split"] for q in rows])
            ix = np.hstack([rng.choice(np.flatnonzero(splits == s), size=(10000, sum(splits == s))) for s in sorted(set(splits))])
            y = np.array([keys[rowkey(q)] for q in rows])
            result = {}
            for arm, ctl in (("wins_A", "menus11"), ("wins_B", "menus11"), ("wins_AB", "menus21"),
                             ("continuous_AB", "menus21"), ("continuous_wins_AB", "menus21")):
                p = np.asarray([q["probs"][arm] for q in rows])
                baseline = softmax(np.asarray([controls[rowkey(q)]["scores"][ctl] for q in rows]) / ts[ds][ctl], axis=1)
                hit = (p.argmax(axis=1) == y).astype(int)
                hit0 = (baseline.argmax(axis=1) == y).astype(int)
                i = np.arange(len(rows))
                result[f"{arm} minus {ctl}"] = {"n": len(rows), "correct": int(hit.sum()),
                    "control_correct": int(hit0.sum()), "accuracy": estimate(hit - hit0, ix),
                    "nll": estimate(np.log(baseline[i, y]) - np.log(p[i, y]), ix)}
            summary[ds][part] = result
    stored_json(OUT / "budget.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "choose", "score", "budget"))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.action == "freeze":
        stored_json(OUT / "plan.json", {"script_sha256": sha(Path(__file__)), "arms": ARMS,
                                       "contrasts": CONTRASTS})
    else:
        assert sha(Path(__file__)) == json.loads((OUT / "plan.json").read_bytes())["script_sha256"]
        {"choose": choose, "score": score, "budget": budget}[args.action]()
