"""Independently derive the five neutral formulation means from raw native replication calls."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax
from scipy.stats import binomtest

from choice_response_analysis import digest
from kev4b_signal_challenge import json_bytes
from kev4b_signal_design import dump, frozen, read


STUDY = Path(__file__).resolve().parents[1]/"results/kev4b_invariance_replication_20261202"
QA = STUDY/"neutral_qa"
FITTED = STUDY.parent/"kev4b_invariance_20261202/rank/fitted.json"
ORDER = list("ABCDE")
VARIANTS = ("word1","word2","word3","format1","format2")


def ready():
    QA.mkdir(parents=True,exist_ok=True)
    frozen(QA/"plan.json",json_bytes({"source":digest(Path(__file__)),
        "history_model":digest(FITTED),"method":"Independent raw response reader. Check exact content IDs, average native probabilities over the five neutral views, and optionally apply frozen AQuA original/neutral temperatures. Never include the original distribution in the five-view average. Confirm paired top-one changes from the untouched item keys only after freezing all outputs."}))


def predict():
    qids = {r["qid"]:r["split"] for r in read(STUDY/"natural_inputs.jsonl")}
    lookup = defaultdict(dict)
    for r in read(STUDY/"natural/responses.jsonl"):
        qid, name = json.loads(r["qid"])
        assert qid in qids and name==r["probe_id"] and name not in lookup[qid]
        assert r["order"]==r["display"]==r["returned_keys"]==ORDER and r["status"]=="ok"
        lookup[qid][name] = softmax(np.asarray(r["logits"],dtype=float))
    assert len(qids)==len(lookup)==1280
    ts = json.loads(FITTED.read_bytes())["params"]["AQuA-RAT"]["temperature"]
    predictions = []
    for qid,split in qids.items():
        p = lookup[qid]
        assert set(p)==set(VARIANTS)|{"original"}
        pooled = np.stack([p[k] for k in VARIANTS]).mean(axis=0)
        raw=p["original"]
        u=softmax(np.log(raw)/ts["original"])
        v=softmax(np.log(pooled)/ts["neutral_mean"])
        assert np.argmax(raw)==np.argmax(u) and np.argmax(pooled)==np.argmax(v)
        predictions.append(dict(qid=qid,split=split,original=ORDER[np.argmax(u)],consensus=ORDER[np.argmax(v)],
                                raw_probabilities=raw.tolist(),mean_probabilities=pooled.tolist(),
                                original_scaled=u.tolist(),mean_scaled=v.tolist()))
    frozen(QA/"predictions.jsonl",dump(predictions))
    frozen(QA/"blind_manifest.json",json_bytes({"responses":digest(STUDY/"natural/responses.jsonl"),
        "model":digest(FITTED),"predictions":digest(QA/"predictions.jsonl"),"n":len(qids)}))


def evaluate():
    assert json.loads((QA/"blind_manifest.json").read_bytes())["predictions"]==digest(QA/"predictions.jsonl")
    predictions=read(QA/"predictions.jsonl"); gold={r["qid"]:r["gold"][0] for r in read(STUDY/"natural_labels.jsonl")}
    assert set(gold)=={p["qid"] for p in predictions}
    result={}
    for name in ["confirm","reserve","all"]:
        qs=[r for r in predictions if name=="all" or r["split"]==name]
        y=np.asarray([ORDER.index(gold[q["qid"]]) for q in qs]); row=np.arange(len(qs))
        a=np.asarray([q["original_scaled"] for q in qs]);b=np.asarray([q["mean_scaled"] for q in qs])
        raw=a.argmax(axis=1); new=b.argmax(axis=1)
        gains=(new==y).astype(int)-(raw==y).astype(int)
        rescued=int(sum(gains==1));harmed=int(sum(gains==-1))
        losses=np.log(a[row,y])-np.log(b[row,y])
        brier=(((b-np.eye(5)[y])**2)-((a-np.eye(5)[y])**2)).sum(axis=1)
        rs=np.random.default_rng(12022026);split=np.asarray([q["split"] for q in qs])
        ix=np.hstack([rs.choice(np.flatnonzero(split==s),size=(10000,sum(split==s))) for s in sorted(set(split))])
        def interval(x):
            return [float(np.mean(x)),*np.quantile(x[ix].mean(axis=1),[.025,.975]).tolist()]
        result[name]=dict(n=len(qs),original_correct=int(sum(raw==y)),new_correct=int(sum(new==y)),
                          changed=int(sum(raw!=new)),rescued=rescued,harmed=harmed,
                          accuracy_delta=interval(gains),nll_delta=interval(losses),brier_delta=interval(brier),
                          exact_p=binomtest(rescued,rescued+harmed,.5).pvalue if rescued+harmed else 1.)
    frozen(QA/"summary.json",json_bytes(result))
    print(json.dumps(result))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=("plan","predict","evaluate"))
    args=ap.parse_args()
    ready()
    if args.action=="predict": predict()
    if args.action=="evaluate": evaluate()
