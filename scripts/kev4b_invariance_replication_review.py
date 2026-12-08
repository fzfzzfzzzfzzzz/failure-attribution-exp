"""Read the two frozen blind natural choices, review a fixed sample of disagreements, and summarize."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from kev4b_invariance_replication_score import STUDY, OPTIONS, save, sha
from kev4b_signal_design import dump, frozen, read, rowkey

OUT=STUDY/"review"
MAX_REVIEW=96


def prepare():
    blind=STUDY/"scoring/natural_blind.jsonl"
    assert sha(blind)==json.loads((STUDY/"scoring/natural_blind_manifest.json").read_bytes())["predictions"]
    inputs={rowkey(q):q for q in read(STUDY/"natural_inputs.jsonl")}
    changed=[q for q in read(blind) if q["choices"]["original"]!=q["choices"]["neutral5"]]
    changed.sort(key=lambda q:hashlib.sha256(("replicate-choice-audit-v1"+q["qid"]).encode()).digest())
    drawn=changed[:MAX_REVIEW]
    prompts=[{k:inputs[rowkey(q)][k] for k in ("qid","evidence","candidates")} for q in drawn]
    assert not any(k in p for p in prompts for k in ("gold","original","neutral5","choices"))
    for i in range(4):
        frozen(OUT/f"questions_{i}.jsonl",dump(prompts[i::4]))
    save(OUT/"selection.json",{"n_disagreements":len(changed),"reviewed":len(drawn),
         "has_complete_disagreements":len(drawn)==len(changed),"method":"Hash-order sample up to 96 without keys, model scores or author rationales."})


def evaluate():
    by_id={q["qid"]:q for q in read(STUDY/"scoring/natural_blind.jsonl")}
    keys={q["qid"]:q["gold"][0] for q in read(STUDY/"natural_labels.jsonl")}
    rows=[]
    for i in range(4):
        inp=read(OUT/f"questions_{i}.jsonl"); ss=read(OUT/f"solutions_{i}.jsonl")
        assert [q["qid"] for q in inp]==[q["qid"] for q in ss]
        for s in ss:
            assert s["reason"] and s["status"] in ("unique","invalid","ambiguous","unresolved")
            assert (s["answer"] in list(OPTIONS)) if s["status"]=="unique" else s["answer"] is None
            q=by_id[s["qid"]];y=keys[s["qid"]]
            a,b=q["choices"]["original"],q["choices"]["neutral5"]
            rows.append({**s,"original":a,"neutral5":b,"official":y,"official_delta":int(b==y)-int(a==y),
                         "math_delta":int(b==s["answer"])-int(a==s["answer"]) if s["status"]=="unique" else None})
    frozen(OUT/"adjudicated.jsonl",dump(rows))
    unique=[q for q in rows if q["status"]=="unique"]
    official=[q["official_delta"] for q in rows];math=[q["math_delta"] for q in unique]
    outcome=lambda signs:{"rescues":signs.count(1),"harms":signs.count(-1),"neither":signs.count(0),"net":sum(signs)}
    select=json.loads((OUT/"selection.json").read_bytes())
    save(OUT/"summary.json",select|{"status":dict(Counter(q["status"] for q in rows)),
        "unique_official_disagreements":[q["qid"] for q in unique if q["answer"]!=q["official"]],
        "official_on_review_sample":outcome(official),"math_on_unique_review_sample":outcome(math)})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("stage",choices=("freeze","prepare","evaluate"))
    args=p.parse_args();OUT.mkdir(exist_ok=True,parents=True)
    if args.stage=="freeze":
        save(OUT/"plan.json",{"max_n":MAX_REVIEW,"method":"If more than 96 disagreements, audit fixed maximum by predeclared hash first; do not extrapolate net blindly.","seed":"replicate-choice-audit-v1","script":sha(Path(__file__))})
    else:
        assert sha(Path(__file__))==json.loads((OUT/"plan.json").read_bytes())["script"]
        {"prepare":prepare,"evaluate":evaluate}[args.stage]()
