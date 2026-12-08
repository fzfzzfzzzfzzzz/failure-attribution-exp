"""Blindly review a hash sample of changes made by the transported duel-win coefficient."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from kev4b_invariance_replication_score import STUDY, save, sha
from kev4b_signal_design import dump, frozen, read


OUT = STUDY.parent / "kev4b_duel_replication_20261202"
REVIEW = OUT / "review"
ADDED = "transfer_wins_B"
CONTROL = "transfer_expected_B"
SEED = "duel-transport-blind-64-v1"


def plan():
    REVIEW.mkdir(parents=True, exist_ok=True)
    save(REVIEW / "plan.json", {
        "methods": [ADDED, CONTROL], "limit": 64, "seed": SEED,
        "script": sha(Path(__file__)),
        "definition": "Restrict to natural questions where choices differ. Sort by SHA256(seed+qid), then take the first 64, or all if fewer. Give reviewer only verbatim question and five candidates. Count independently unique solutions separately from official keys. Report bounds for unresolved sampled cases and coverage of unsampled changes. No extrapolation.",
    })


def prepare():
    predictions = OUT / "scoring/natural_blind.jsonl"
    items = read(predictions)
    questions = {q["qid"]: q for q in read(STUDY / "natural_inputs.jsonl")}
    assert len(items) == len(questions) == 1280
    changed = [q["qid"] for q in items if q["choices"][ADDED] != q["choices"][CONTROL]]
    changed.sort(key=lambda k: hashlib.sha256((SEED+k).encode()).digest())
    prompts = [{field: questions[k][field] for field in ("qid", "evidence", "candidates")} for k in changed[:64]]
    for i in range(4):
        frozen(REVIEW / f"questions_{i}.jsonl", dump(prompts[i::4]))
    save(REVIEW / "selection.json", {"all_changes": len(changed), "drawn": len(prompts), "predictions": sha(predictions)})


def evaluate():
    path = OUT / "scoring/natural_blind.jsonl"
    select = json.loads((REVIEW / "selection.json").read_bytes())
    assert sha(path) == select["predictions"]
    predictions = {q["qid"]: q["choices"] for q in read(path)}
    gold = {q["qid"]: q["gold"][0] for q in read(STUDY / "natural_labels.jsonl")}
    records = []
    for i in range(4):
        prompts = read(REVIEW / f"questions_{i}.jsonl")
        solutions = read(REVIEW / f"solutions_{i}.jsonl")
        assert [q["qid"] for q in prompts] == [q["qid"] for q in solutions]
        for s in solutions:
            key = s["qid"]
            known = s["status"] == "unique"
            assert s["status"] in ("unique", "ambiguous", "invalid", "unresolved") and s["reason"]
            assert s["answer"] in list("ABCDE") if known else s["answer"] is None
            after, before = predictions[key][ADDED], predictions[key][CONTROL]
            assert after != before
            records.append({**s, "control": before, "with_wins": after, "official": gold[key],
                            "official_delta": int(after == gold[key]) - int(before == gold[key]),
                            "solved_delta": int(after == s["answer"]) - int(before == s["answer"]) if known else None})
    frozen(REVIEW / "adjudicated.jsonl", dump(records))
    unique = [q for q in records if q["status"] == "unique"]
    def outcome(rows, metric):
        c = Counter(q[metric] for q in rows)
        return {"rescues": c[1], "harms": c[-1], "both_wrong": c[0], "net": c[1] - c[-1]}
    checked = outcome(unique, "solved_delta")
    remaining = len(records) - len(unique)
    save(REVIEW / "summary.json", {
        **select, "statuses": dict(Counter(q["status"] for q in records)),
        "official_all_reviewed": outcome(records, "official_delta"),
        "official_on_unique": outcome(unique, "official_delta"), "solved_unique": checked,
        "official_disagrees_with_unique": sum(q["official"] != q["answer"] for q in unique),
        "sample_net_envelope_if_every_nonunique_were_assigned_a_key": [checked["net"]-remaining, checked["net"]+remaining],
    })


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("plan", "prepare", "evaluate"))
    action = ap.parse_args().action
    plan()
    if action == "prepare":
        prepare()
    if action == "evaluate":
        evaluate()
