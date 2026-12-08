"""Paired stratified cluster intervals for two transported CommonsenseQA regressions."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from kev4b_signal_design import frozen, read, rowkey
from kev4b_three_design import sha


STUDY=Path(__file__).resolve().parents[1]/"results/kev4b_cross_benchmark_20261202"
OUT=STUDY/"feature_transfer"
SCORING=STUDY/"scoring"
PARTS=("arc","race")
WAVES=("confirm","reserve")
ARMS=("original","original_plus_wins")
METRICS=("accuracy","log_loss","brier")
DRAWS=10000
SEED=120246591


def lock(name,value):
    frozen(OUT/name,(json.dumps(value,indent=2,allow_nan=False)+"\n").encode())


def plan():
    lock("paired_plan.json", {"script_sha256":sha(Path(__file__)), "csqa_fit_sha256":sha(OUT/"csqa_fit.json"),
         "model_order":ARMS,"contrast":"original_plus_wins minus original; both are fitted on 1280 labeled historical CommonsenseQA and fully frozen",
         "draws":DRAWS,"seed":SEED,"metrics":"Top-1 accuracy, natural-log loss, multiclass Brier=sum over four classes. Report 95% paired percentile interval separately per test dataset and wave and pooled across the two waves.",
         "resampling":"Within each wave draw original number of units with replacement: one whole question on ARC, one complete original passage with all its selected questions on RACE. Identical draws for both arms and all metrics. Divide each wave sum by its replicate's number of questions and weight waves equally for the pooled point estimate and its interval (both waves originally have 300 questions).",
         "hygiene":"Both feature prediction files must exist and both primary scoring manifests and input/bundle/prediction digests validate before reading either test key."})


def stage():
    meta={}
    feature={}
    for p in PARTS:
        mpath=SCORING/f"{p}_manifest.json"
        m=json.loads(mpath.read_bytes())
        for k,path in (("predictions",SCORING/f"{p}_blind.jsonl"), ("bundle",STUDY/f"{p}_bundles.jsonl"),
                       ("inputs",STUDY/f"{p}_inputs.jsonl"),("lock",SCORING/"plan.json")):
            assert m[k]==sha(path)
        fp=OUT/f"{p}_blind.jsonl"
        mrows=read(SCORING/f"{p}_blind.jsonl")
        feature[p]=read(fp)
        assert len(mrows)==len(feature[p])==600 and len(set(map(rowkey,mrows)))==600
        for base,new in zip(mrows,feature[p],strict=True):
            assert rowkey(base)==rowkey(new) and all(base[k]==new[k] for k in ("group","split"))
            assert set(new["log_prob"])==set(ARMS)
            assert "ABCD"[np.argmax(new["log_prob"]["original"])]==base["choices"]["original"]
        meta[p]={"frozen_feature_predictions":sha(fp),"scoring_manifest":sha(mpath)}
    lock("paired_blind_manifest.json",{"plan":sha(OUT/"paired_plan.json"),"panels":meta})
    return feature


def score_vectors(rows,keys):
    y=np.asarray(["ABCD".index(keys[rowkey(r)]) for r in rows])
    targets=np.eye(4)[y]
    arms={}
    choices=[]
    for a in ARMS:
        logp=np.array([r["log_prob"][a] for r in rows])
        prob=np.exp(logp)
        assert prob.shape==(len(rows),4) and np.isfinite(logp).all() and np.allclose(prob.sum(axis=1),1.,atol=1e-13)
        picks=np.argmax(logp,axis=1)
        hit=(picks==y).astype(float)
        nll=-logp[np.arange(len(rows)),y]
        brier=((prob-targets)**2).sum(axis=1)
        assert np.allclose(brier,1.+(prob**2).sum(axis=1)-2*prob[np.arange(len(rows)),y])
        arms[a]=np.column_stack([hit,nll,brier])
        choices.append(picks)
    d=arms[ARMS[1]]-arms[ARMS[0]]
    changed=choices[0]!=choices[1]
    counts={"questions":len(rows),"changed":int(changed.sum()),"rescued":int(sum(d[:,0]==1)),"harmed":int(sum(d[:,0]==-1)),
            "both_wrong_after_change":int(sum(changed & (d[:,0]==0)))}
    assert counts["changed"]==counts["rescued"]+counts["harmed"]+counts["both_wrong_after_change"]
    return arms,d,counts


def resample(rows,d,rng,p):
    units=defaultdict(list)
    for i,q in enumerate(rows):
        units[q["group"]].append(i)
    groups=[units[k] for k in sorted(units)]
    size=np.array([len(g) for g in groups])
    assert (np.all(size==1) if p=="arc" else np.all((size>=2)&(size<=4)))
    totals=np.stack([d[g].sum(axis=0) for g in groups])
    n=len(groups)
    w=rng.multinomial(n,np.full(n,1./n),size=DRAWS)
    return (w @ totals)/(w @ size)[:,None],n


def summarize(arms,d,counts,draws):
    interval=np.quantile(draws,[.025,.975],axis=0).T
    return {**counts,"arms":{a:dict(zip(METRICS,arm.mean(axis=0).tolist(),strict=True))|
                                 {"correct":int(arm[:,0].sum())} for a,arm in arms.items()},
            "paired_delta":{k:{"estimate":float(v),"ci95":b.tolist()} for k,v,b in zip(METRICS,d.mean(axis=0),interval,strict=True)}}


def score():
    plan()
    features=stage()
    result={}
    for j,p in enumerate(PARTS):
        ys=read(STUDY/f"{p}_labels.jsonl")
        keys={rowkey(q):q["gold"][0] for q in ys}
        assert keys.keys()==set(map(rowkey,features[p]))
        rng=np.random.default_rng(SEED+j)
        panel={}
        reps=[]
        groups=set()
        for w in WAVES:
            rows=[r for r in features[p] if r["split"]==w]
            assert len(rows)==300 and groups.isdisjoint(q["group"] for q in rows)
            groups.update(q["group"] for q in rows)
            arms,d,counts=score_vectors(rows,keys)
            draws,n=resample(rows,d,rng,p)
            counts["units"]=n
            reps.append(draws)
            panel[w]=summarize(arms,d,counts,draws)
        arms,d,counts=score_vectors(features[p],keys)
        counts["units"]=len(groups)
        panel["all"]=summarize(arms,d,counts,np.mean(reps,axis=0))
        result[p]=panel
        print(p,panel["all"]["paired_delta"],"rescues/harms",counts["rescued"],counts["harmed"])
    lock("paired.json",{"plan_sha256":sha(OUT/"paired_plan.json"),"blind_sha256":sha(OUT/"paired_blind_manifest.json"),
         "test_keys_sha256":{p:sha(STUDY/f"{p}_labels.jsonl") for p in PARTS},"by_dataset":result})


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=("plan","score"))
    action=ap.parse_args().action
    (plan if action=="plan" else score)()
