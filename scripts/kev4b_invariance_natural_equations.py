"""Hold out a prospectively chosen stem-only sample for unsolved equation prompts on real math."""
import argparse
import hashlib
import json
from pathlib import Path
from itertools import combinations

from kev4b_signal_design import dump, frozen, read


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/kev4b_invariance_20261202"
DIR = OUT / "natural_equations"
SEED = "unseen-nat-stem-only-equations-40x2-v1"


def select():
    qs=[q for q in read(OUT/"natural_inputs.jsonl") if q["dataset"]=="AQuA-RAT"]
    reviewed={q["qid"] for q in read(OUT/"math_audit/adjudicated.jsonl")}
    rows=[]
    for wave in ("confirm","reserve"):
        candidates=[q for q in qs if q["split"]==wave and q["qid"] not in reviewed]
        ordered=sorted(candidates,key=lambda q:hashlib.sha256((SEED+q["qid"]).encode()).digest())
        rows.extend([{"qid":q["qid"],"split":wave,"stem":q["evidence"]} for q in ordered[:40]])
    assert len({q["qid"] for q in rows})==80
    for i in range(4):
        frozen(DIR/f"stems_{i}.jsonl",dump(rows[i::4]))
    plan={"sampling":"40 per fixed panel, hash-selected before predictions, excluding 32 prior blind-review items so authors have not seen keys.",
          "inputs_to_author":"Original stem only, without options, scores, gold, source rationale. Write a logically equivalent unsolved equation or independent public-quantity relation. Explicitly skip ambiguous/missing/no sensible relation. No numerical simplification that supplies the answer; keep operands in original form.",
          "comparison":"Original plus blind formulator's relation vs a matched generic math instruction and original. All five options/keys, order, and native model are identical. Fixed selection = arithmetic mean of original and relation probabilities. Also report relation alone + mean of matched generic and original, no training.",
          "controls":"All eligible stem IDs locked before scores; report skipped IDs and reasons. Excluded or rejected cases keep original in intent-to-treat panel of 80. This costs an additional model-authored translation and supplies reasoning structure beyond neutral formatting. Conditional on the selected sample and independent equivalence checks."}
    frozen(DIR/"plan.json",(json.dumps(plan,indent=2)+"\n").encode())


def merge():
    annotated=[]
    skipped=[]
    choices=[
        "Identify the quantity requested in the question.",
        "Use the given information.",
        "Express the relationships in the stated units.",
        "Keep the original conditions in view.",
        "Check the proposed result against those conditions.",
        "Consider the five available choices independently.",
    ]
    neutral=[" ".join(v) for n in range(1,len(choices)+1) for v in combinations(choices,n)]
    for i in range(4):
        qs=read(DIR/f"stems_{i}.jsonl")
        fs=read(DIR/f"forms_{i}.jsonl")
        assert len(qs)==len(fs)==20
        for q,f in zip(qs,fs,strict=True):
            assert q["qid"]==f["qid"] and f["reason"]
            if f["relation"] is None:
                skipped.append(dict(qid=q["qid"],split=q["split"],reason=f["reason"]))
            else:
                words=len(f["relation"].split())
                control=min(neutral,key=lambda s:abs(len(s.split())-words))
                annotated.append(dict(dataset="AQuA-RAT",qid=q["qid"],
                                      relation="Unsolved setup: "+f["relation"],sham="Unsolved setup: "+control))
    assert len(annotated)+len(skipped)==80
    frozen(OUT/"natural_equation_annotations.jsonl",dump(annotated))
    frozen(DIR/"skipped.jsonl",dump(skipped))
    print(len(annotated),"eligible natural questions,",len(skipped),"skipped.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["select","merge"])
    args=p.parse_args();DIR.mkdir(exist_ok=True,parents=True)
    {"select":select,"merge":merge}[args.stage]()
