"""Select a prospective label audit and score its already frozen, question-only solutions."""
import argparse
from collections import Counter
import json
from pathlib import Path

from choice_response_data import ROOT, as_jsonl, frozen_write, rows, sha


STUDY = ROOT / "results/kev4b_invariance_20261202"
OUT = STUDY / "math_audit"
SEED = "question-only-16-per-panel-math-audit-v1"


def select():
    inputs = rows(STUDY / "natural_inputs.jsonl")
    selected = []
    for split in ("confirm", "reserve"):
        group = [r for r in inputs if r["dataset"] == "AQuA-RAT" and r["split"] == split]
        assert len(group) == 160
        ranked = sorted(group, key=lambda r: sha((SEED + "|" + r["qid"]).encode()))
        selected.extend({key: r[key] for key in ("qid", "split", "evidence", "candidates")} for r in ranked[:16])
    stored = frozen_write(OUT / "questions.jsonl", as_jsonl(selected))
    frozen_write(OUT / "plan.json", (json.dumps(dict(seed=SEED, item_hash=stored, size=32,
                 selector="First 16 per panel in SHA-256 seed and upstream ID hash order, before any scores. Only stem and options given to solver.",
                 scoring="Unique literal answer agrees/disagrees with official; separately count ambiguity, invalid item, or unresolved."), indent=2) + "\n").encode())


def evaluate():
    prompts = rows(OUT / "questions.jsonl")
    solutions = rows(OUT / "solutions.jsonl")
    assert sha((OUT / "questions.jsonl").read_bytes()) == json.loads((OUT / "plan.json").read_bytes())["item_hash"]
    sol_hash = sha((OUT / "solutions.jsonl").read_bytes())
    assert sol_hash == (OUT / "solutions.sha256").read_text().strip()
    assert len(prompts) == len(solutions) == len({r["qid"] for r in solutions}) == 32
    lookup = {r["qid"]: r for r in solutions}
    keys = {r["qid"]: r["gold"][0] for r in rows(STUDY / "natural_labels.jsonl") if r["dataset"] == "AQuA-RAT"}
    scored = []
    for q in prompts:
        s = lookup[q["qid"]]
        assert s["status"] in {"unique", "ambiguous", "invalid", "unresolved"} and s["reason"]
        assert (s["answer"] in list("ABCDE")) if s["status"] == "unique" else s["answer"] is None
        scored.append(dict(**s, split=q["split"], official=keys[q["qid"]], agrees=keys[q["qid"]] == s["answer"] if s["answer"] else None))
    summary = {}
    for split in ("confirm", "reserve", "all"):
        subset = [r for r in scored if split == "all" or r["split"] == split]
        unique = [r for r in subset if r["status"] == "unique"]
        summary[split] = dict(n=len(subset), statuses=dict(Counter(r["status"] for r in subset)),
                              unique_agree=sum(r["agrees"] for r in unique), unique_disagree=sum(not r["agrees"] for r in unique))
    frozen_write(OUT / "adjudicated.jsonl", as_jsonl(scored))
    frozen_write(OUT / "summary.json", (json.dumps(dict(solutions_sha256=sol_hash, summary=summary), indent=2) + "\n").encode())
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("select", "score"))
    OUT.mkdir(exist_ok=True, parents=True)
    (select if parser.parse_args().action == "select" else evaluate)()
