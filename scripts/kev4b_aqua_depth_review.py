"""Draw a blind mathematical audit of depth-disagreement cases before inspecting official keys."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from kev4b_signal_design import dump, frozen, read, rowkey
from kev4b_three_design import sha


ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "results/kev4b_aqua_depth_20261202"
OUT = STUDY / "review"


def draw():
    manifest = json.loads((STUDY/"scoring/test_manifest.json").read_bytes())
    path = STUDY/"scoring/test_blind.jsonl"
    assert sha(path)==manifest["predictions"]
    prob = read(path)
    inputs = {rowkey(r):r for r in read(STUDY/"test_inputs.jsonl")}
    eligible = []
    for p in prob:
        choices = {k:"ABCDE"[np.argmax(v)] for k,v in p["log_prob"].items()}
        if len({choices[k] for k in ("D1","D2","D3")}) > 1:
            priority = hashlib.sha256(("aqua-depth-review-v1/"+p["qid"]).encode()).hexdigest()
            eligible.append((priority,p,choices))
    blind = []
    index = []
    for wave in sorted({p["split"] for p in prob}):
        rows = sorted([e for e in eligible if e[1]["split"]==wave],key=lambda e:e[0])[:8]
        for _,p,choices in rows:
            question = inputs[rowkey(p)]
            token = f"Q{len(blind)+1:02d}"
            blind.append({"case":token,"question":question["evidence"],"options":question["candidates"]})
            index.append({"case":token,"dataset":p["dataset"],"qid":p["qid"],"split":p["split"],
                          "original":p["original_top"],"choices":choices})
    OUT.mkdir(parents=True,exist_ok=True)
    frozen(OUT/"questions.jsonl",dump(blind))
    frozen(OUT/"index.jsonl",dump(index))


def adjudicate():
    reviews = read(OUT/"review_first.jsonl") + read(OUT/"review_second.jsonl")
    index = {q["case"]:q for q in read(OUT/"index.jsonl")}
    assert set(index)=={q["case"] for q in reviews} and len(index)==len(reviews)
    keys = {rowkey(q):q["gold"][0] for q in read(STUDY/"test_labels.jsonl")}
    answers = []
    for q in reviews:
        r = index[q["case"]]
        gold = keys[rowkey(r)]
        status = "unique" if q["status"] in ("solved","unique") else q["status"]
        answers.append({**r,"gold":gold,"review_status":status,"review_answer":q["answer"],"reason":q["reason"]})
    summary = {"n":len(answers),"status":dict(Counter(q["review_status"] for q in answers)),
               "by_status":{}}
    for status in sorted({q["review_status"] for q in answers}):
        sample = [q for q in answers if q["review_status"]==status and q["review_answer"] is not None]
        summary["by_status"][status] = {"n_with_answer":len(sample),
            "official_agrees":sum(q["gold"]==q["review_answer"] for q in sample),
            "correct_to_independent_answer":{a:sum(q["choices"][a]==q["review_answer"] for q in sample)
                for a in ("P","R","D1","D2","D3")}}
    frozen(OUT/"adjudicated.jsonl",dump(answers))
    frozen(OUT/"summary.json",(json.dumps(summary,indent=2)+"\n").encode())
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",nargs="?",choices=("draw","adjudicate"),default="draw")
    action = parser.parse_args().action
    (draw if action=="draw" else adjudicate)()
