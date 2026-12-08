"""Check the original vs frozen primary on manually verifiable math and numeric-template sensitivity."""
import argparse
from collections import Counter
import json
import numpy as np
from pathlib import Path

from kev4b_invariance_mechanism import BASE, IDS, ci, gold, save, sha
from kev4b_signal_design import dump, frozen, read, rowkey


OUT=BASE/"answer_audit"
EQUATION=BASE/"natural_equations/answer_audit"


def prior_reviews():
    out={q["qid"]:{k:q[k] for k in ("qid","status","answer","reason")} for q in read(BASE/"math_audit/adjudicated.jsonl")}
    for i in range(3):
        qs=read(EQUATION/f"questions_{i}.jsonl")
        sol=read(EQUATION/f"solutions_{i}.jsonl")
        assert [q["qid"] for q in qs]==[v["qid"] for v in sol]
        for v in sol:
            assert v["qid"] not in out
            assert v["status"] in ("unique","ambiguous","invalid","unresolved")
            assert (v["answer"] in list(IDS)) if v["status"]=="unique" else v["answer"] is None
            out[v["qid"]]=v
    assert len(out)==93
    return out


def prepare():
    reviewed=prior_reviews()
    qs={rowkey(q):q for q in read(BASE/"natural_inputs.jsonl")}
    choices=read(BASE/"rank/choices.jsonl")
    missing=[]
    for q in choices:
        if q["dataset"]!="AQuA-RAT" or q["choice"]==q["original_choice"] or q["qid"] in reviewed:
            continue
        r=qs[rowkey(q)]
        missing.append({k:r[k] for k in ("qid","evidence","candidates")})
    frozen(OUT/"extra_questions.jsonl",dump(missing))
    print("Additional blind rating items:",len(missing))


def tally(rows,name,ref,keys):
    gains=losses=changes=first=second=0
    for q in rows:
        a,b=np.argmax(q["probs"][name]),np.argmax(q["probs"][ref])
        y=keys[rowkey(q)]
        first+=a==y
        second+=b==y
        changes+=a!=b
        gains+=a==y and b!=y
        losses+=a!=y and b==y
    return {"n":len(rows),"reference_correct":int(second),"method_correct":int(first),
            "changes":int(changes),"rescues":int(gains),"harms":int(losses)}


def score():
    reviews=prior_reviews()
    new=read(OUT/"extra_solutions.jsonl")
    assert {q["qid"] for q in new}=={q["qid"] for q in read(OUT/"extra_questions.jsonl")}
    assert len(new)==len({q["qid"] for q in new})
    for v in new:
        assert v["qid"] not in reviews and v["reason"]
        reviews[v["qid"]]=v
    pp=read(BASE/"rank/blind.jsonl")
    keys=gold(BASE/"new_labels.jsonl")
    math=[q for q in pp if q["dataset"]=="AQuA-RAT"]
    changed=[q for q in math if np.argmax(q["probs"]["primary"])!=np.argmax(q["probs"]["original"])]
    assert all(q["qid"] in reviews for q in changed)
    reviewed={("AQuA-RAT",k):IDS.index(v["answer"]) for k,v in reviews.items() if v["status"]=="unique"}
    mask={rowkey(q):q["keep_numeric_template_sensitivity"] for q in read(BASE/"template_audit/blind_mask.jsonl")}
    eq=read(BASE/"natural_equations/blind.jsonl")
    eq_keys={q["qid"] for q in eq if q["eligible"]}
    clean_eq=[q for q in eq if q["eligible"] and rowkey(q) in reviewed]
    assert len(eq_keys)==61 and len([q for q in eq if q["eligible"]])==61
    eq_status=Counter(reviews[k]["status"] for k in eq_keys)
    out={"scope":"Changed official keys were never used to select primary; independent model math judgments are secondary.",
         "equation_ratings_histogram":dict(eq_status),"equation_unique_official_agree":sum(reviewed[rowkey(q)]==keys[rowkey(q)] for q in clean_eq),
         "equation_unique_n":len(clean_eq),"equation_mean_on_unique":tally(clean_eq,"relation_mean","original",reviewed),
         "equation_alone_on_unique":tally(clean_eq,"relation","original",reviewed),
         "primary_all_math":tally(math,"primary","original",keys),
         "primary_changed_math_quality":dict(Counter(reviews[q["qid"]]["status"] for q in changed)),
         "primary_changed_unique_math":tally([q for q in changed if rowkey(q) in reviewed],"primary","original",reviewed),
         "official_primary_after_numeric_template_exclusion":tally([q for q in math if mask[rowkey(q)]],"primary","original",keys)}
    save(OUT/"summary.json",out)
    frozen(OUT/"adjudicated.jsonl",dump(list(reviews.values())))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("stage",choices=("freeze","prepare","score"))
    args=ap.parse_args();OUT.mkdir(exist_ok=True,parents=True)
    if args.stage=="freeze":
        save(OUT/"plan.json",{"script":sha(Path(__file__)),"scope":"Previously rated 32+61 and every remaining discordant primary-vs-original AQuA question selected using only top choices. No corrected aggregate NLL on an incomplete audit."})
    else:
        assert sha(Path(__file__))==json.loads((OUT/"plan.json").read_bytes())["script"]
        {"prepare":prepare,"score":score}[args.stage]()
