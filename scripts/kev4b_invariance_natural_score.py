"""Select an answer using a blind, unsolved natural-math representation and evaluate it."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax

from kev4b_invariance_mechanism import BASE, IDS, ci, gold, save, sha
from kev4b_signal_design import dump, frozen, read, rowkey

OUT=BASE/"natural_equations"
METHODS=("original","relation","sham","relation_mean","sham_mean")


def predict():
    old={rowkey(q):q for q in read(BASE/"new_bundles.jsonl")}
    extra={rowkey(q):q for q in read(BASE/"natural_equation_bundles.jsonl")}
    annotations={rowkey(q) for q in read(BASE/"natural_equation_annotations.jsonl")}
    assert extra.keys()==annotations
    rows=[]
    for q in sum([read(OUT/f"stems_{i}.jsonl") for i in range(4)],[]):
        k=("AQuA-RAT",q["qid"])
        p0=softmax(old[k]["views"]["original"]["logits"])
        if k in extra:
            assert extra[k]["pool"]==list(IDS)
            ps=[softmax(extra[k]["extra_views"][v]["logits"]) for v in ("relation","sham")]
        else:
            ps=[p0,p0]
        probs=dict(zip(METHODS,[p0,*ps,(p0+ps[0])/2,(p0+ps[1])/2],strict=True))
        rows.append(dict(dataset=k[0],qid=k[1],split=q["split"],eligible=k in extra,
                         chosen=IDS[np.argmax(probs["relation_mean"])],probs={a:p.tolist() for a,p in probs.items()}))
    assert len(rows)==80
    frozen(OUT/"blind.jsonl",dump(rows))
    save(OUT/"blind_manifest.json",{"predictions":sha(OUT/"blind.jsonl"),"extra_views":sha(BASE/"natural_equation_bundles.jsonl"),
                                    "annotations":sha(BASE/"natural_equation_annotations.jsonl"),"n":len(rows)})


def score(rows,keys):
    n=len(rows); y=np.array([keys[rowkey(q)] for q in rows])
    split=np.array([q["split"] for q in rows]); rng=np.random.default_rng(2120347)
    ix=np.hstack([rng.choice(np.flatnonzero(split==s),size=(10000,sum(split==s))) for s in sorted(set(split))])
    values={}; out={"n":n,"methods":{},"comparisons":{}}
    for name in METHODS:
        p=np.asarray([q["probs"][name] for q in rows])
        hit=(p.argmax(axis=1)==y).astype(int)
        nll=-np.log(np.maximum(p[np.arange(n),y],1e-15)); brier=((p-np.eye(5)[y])**2).sum(axis=1)
        values[name]={"accuracy":hit,"nll":nll,"brier":brier}
        out["methods"][name]={"correct":int(hit.sum()),"nll":float(nll.mean()),"brier":float(brier.mean())}
    for name,ref in (("relation_mean","original"),("relation_mean","sham_mean"),("relation","original"),("relation","sham")):
        a,b=values[name],values[ref]
        difference=a["accuracy"]-b["accuracy"]
        out["comparisons"][f"{name} minus {ref}"]={"rescues":int(sum(difference>0)),"harms":int(sum(difference<0)),
              **{m:ci(a[m]-b[m],ix) for m in a}}
    return out


def evaluate():
    assert sha(OUT/"blind.jsonl")==json.loads((OUT/"blind_manifest.json").read_bytes())["predictions"]
    qs=read(OUT/"blind.jsonl"); keys=gold(BASE/"new_labels.jsonl")
    out={"all80":score(qs,keys),"eligible":score([q for q in qs if q["eligible"]],keys)}
    for split in ("confirm","reserve"):
        out[split]=score([q for q in qs if q["split"]==split],keys)
    save(OUT/"summary.json",out)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("stage",choices=("freeze","predict","evaluate"))
    args=ap.parse_args()
    if args.stage=="freeze":
        save(OUT/"score_plan.json",{"script":sha(Path(__file__)),
              "primary":"Mean original and actual formulator relation; original on skips. Compare against original and mean original + generic text. Main ITT all 80, report eligible and two panels."})
    else:
        assert sha(Path(__file__))==json.loads((OUT/"score_plan.json").read_bytes())["script"]
        {"predict":predict,"evaluate":evaluate}[args.stage]()
