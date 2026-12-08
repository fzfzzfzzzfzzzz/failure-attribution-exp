"""Post-scoring comparison of four unanimous opponent victories and selected B fits."""
import argparse
from collections import Counter, defaultdict

import numpy as np

from kev4b_complement_cycles import PREVIOUS, STUDY, estimate, stored_json
from kev4b_complement_review import indexed, labels
from kev4b_signal_design import dump, frozen, read, rowkey


OUT = STUDY / "switch"


def make_rows():
    features = indexed(STUDY / "stability/blind.jsonl")
    model = indexed(STUDY / "model/blind.jsonl")
    assert features.keys() == model.keys()
    rows = []
    for key, q in features.items():
        original = q["pool"][q["rank"].index(1)]
        totals = np.array(q["A"]) + np.array(q["B"])
        every = np.flatnonzero(totals == 4)
        assert len(every) <= 1
        winner = q["pool"][every[0]] if len(every) else None
        z = model[key]["probs"]
        methods = {"four_vs_original": [winner or original, original]}
        for arm, ref in [("wins_B", "expected_B"), ("transfer_wins_B", "transfer_expected_B")]:
            methods[arm + "_vs_" + ref] = [q["pool"][np.argmax(z[m])] for m in (arm, ref)]
        rows.append({k: q[k] for k in ("qid", "dataset", "split")} |
                    {"original": original, "four_winner": winner, "comparisons": methods})
    return rows


def pending(rows):
    reviews = {q["qid"] for q in read(STUDY / "review/adjudicated.jsonl")}
    inputs = indexed(PREVIOUS / "inputs.jsonl")
    extra = []
    for q in rows:
        if q["dataset"] == "AQuA-RAT" and q["qid"] not in reviews and any(a != b for a, b in q["comparisons"].values()):
            extra.append({k: inputs[rowkey(q)][k] for k in ("qid", "evidence", "candidates")})
    frozen(OUT / "extra_questions.jsonl", dump(extra))
    print("Extra discordant math questions:", len(extra))


def run(rows):
    keys = labels(PREVIOUS / "labels.jsonl")
    reviews = {q["qid"]: q for q in read(STUDY / "review/adjudicated.jsonl")}
    extra = read(OUT / "extra_solutions.jsonl")
    assert {q["qid"] for q in extra} == {q["qid"] for q in read(OUT / "extra_questions.jsonl")}
    reviews.update({q["qid"]: q for q in extra})
    out = defaultdict(dict)
    for ds in sorted(set(q["dataset"] for q in rows)):
        for panel in ("confirm", "reserve", "main", "external"):
            qs = [q for q in rows if q["dataset"] == ds and (q["split"] == panel or
                  (panel == "main" and q["split"] in ("confirm", "reserve")))]
            if not qs:
                continue
            rng = np.random.default_rng(202612024)
            s = np.array([q["split"] for q in qs])
            ix = np.hstack([rng.choice(np.flatnonzero(s == v), size=(10000, sum(s == v))) for v in sorted(set(s))])
            result = {"n": len(qs), "four_winner_exists": sum(q["four_winner"] is not None for q in qs),
                      "four_winner_is_original": sum(q["four_winner"] == q["original"] for q in qs)}
            for name in qs[0]["comparisons"]:
                diff, adjudicated = [], Counter()
                original_hits, method_hits, neither = 0, 0, 0
                for q in qs:
                    a, b = q["comparisons"][name]
                    gold = "ABCDE"[keys[rowkey(q)]]
                    method_hits += a == gold
                    original_hits += b == gold
                    diff.append(int(a == gold) - int(b == gold))
                    neither += a != b and a != gold and b != gold
                    if ds == "AQuA-RAT" and a != b:
                        v = reviews[q["qid"]]
                        adjudicated[v["status"]] += 1
                        if v["status"] == "unique":
                            adjudicated["rescued"] += a == v["answer"]
                            adjudicated["harmed"] += b == v["answer"]
                delta = np.asarray(diff)
                result[name] = {"reference_correct": original_hits, "method_correct": method_hits,
                                "rescued": int(sum(delta > 0)), "harmed": int(sum(delta < 0)),
                                "neither_after_switch": neither, "accuracy_delta": estimate(delta, ix),
                                "math_review": dict(adjudicated)}
            out[ds][panel] = result
    stored_json(OUT / "summary.json", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("select", "score"))
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    {"select": pending, "score": run}[args.action](make_rows())
