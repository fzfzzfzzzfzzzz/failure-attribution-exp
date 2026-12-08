"""Blind selection across equivalent problem representations and external difficulty controls."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from kev4b_invariance_mechanism import BASE, IDS, ci, gold, save, sha
from kev4b_signal_design import dump, frozen, read, rowkey


OUT = BASE / "structured"
GROUPS = {"original": ("original",), "table": ("table",), "relation": ("relation",), "inverse": ("inverse",),
          "neutral4": ("original","word1","word2","word3"), "fact_pair": ("original","table"),
          "equation_pair": ("relation","inverse"), "structured4": ("original","table","relation","inverse")}
PAIRS = [("structured4","original"), ("structured4","neutral4"), ("equation_pair","fact_pair"),
         ("inverse","original"), ("relation","original"), ("table","original")]


def choose(views, extra):
    """All inputs are native five-way logits in the original A-E order."""
    combined = views | extra
    p = {key:softmax(np.asarray(combined[key]["logits"], dtype=float)) for block in GROUPS.values() for key in block}
    assert all(v.shape==(5,) and np.isfinite(v).all() for v in p.values())
    return {name:np.mean([p[k] for k in keys],axis=0).tolist() for name,keys in GROUPS.items()}


def predict():
    qs = {rowkey(q):q for q in read(BASE/"new_bundles.jsonl") if q["dataset"]=="ExactMath5"}
    es = {rowkey(q):q for q in read(BASE/"exact_extra_bundles.jsonl")}
    assert qs.keys()==es.keys() and len(qs)==400
    result=[]
    for k,q in qs.items():
        assert q["pool"]==es[k]["pool"]==list(IDS)
        p=choose(q["views"],es[k]["extra_views"])
        result.append({**{field:q[field] for field in ("dataset","qid","split","source_split")},"probs":p,
                       "choice":IDS[np.argmax(p["structured4"])]})
    frozen(OUT/"blind.jsonl",dump(result))
    save(OUT/"blind_manifest.json",{"file":sha(OUT/"blind.jsonl"),"items":len(result),
                                    "main":sha(BASE/"new_bundles.jsonl"),"extra":sha(BASE/"exact_extra_bundles.jsonl")})


def evaluate_rows(qs,keys,bootstrap):
    idx=np.arange(len(qs)); y=np.array([keys[rowkey(q)] for q in qs])
    groups=np.array([q["source_split"] for q in qs])
    if bootstrap:
        rng=np.random.default_rng(2120344)
        ix=np.hstack([rng.choice(idx[groups==g],size=(10000,sum(groups==g))) for g in sorted(set(groups))])
    out={"n":len(qs),"methods":{},"paired":{}}
    arrays={}
    for name in GROUPS:
        p=np.array([q["probs"][name] for q in qs])
        win=p.argmax(axis=1)
        hit=(win==y).astype(int)
        vals={"accuracy":hit,"nll":-np.log(np.maximum(p[idx,y],1e-15)),
              "brier":np.square(p-np.eye(5)[y]).sum(axis=1)}
        arrays[name]=vals
        out["methods"][name]={"correct":int(hit.sum()),"nll":float(vals["nll"].mean()),"brier":float(vals["brier"].mean())}
    for name,ref in PAIRS:
        v,u=arrays[name],arrays[ref]
        delta=v["accuracy"]-u["accuracy"]
        m={"rescue":int(sum(delta>0)),"harm":int(sum(delta<0))}
        for metric in v:
            diff=v[metric]-u[metric]
            m[metric]=ci(diff,ix) if bootstrap else float(diff.mean())
        out["paired"][f"{name} minus {ref}"]=m
    changed = np.array([len({np.argmax(q["probs"][name]) for name in ("original","table","relation","inverse")})>1 for q in qs])
    oa=arrays["original"]["accuracy"]
    out["risk"]={"unstable":int(changed.sum()),"stable":int((~changed).sum()),
                 "original_errors_unstable":int(sum(1-oa[changed])),"original_errors_stable":int(sum(1-oa[~changed]))}
    return out


def option_features(inputs):
    vv = np.array([int(c["text"]) for c in inputs["candidates"]])
    sorted_x = np.sort(vv)
    step = sorted_x[1]-sorted_x[0]
    assert np.all(np.diff(sorted_x)==step)
    fs=[np.argsort(np.argsort(vv)), np.log1p(vv), np.log1p(vv)/np.log1p(vv.mean()),
        np.array([len(str(n)) for n in vv]), np.array([sum(int(c) for c in str(n)) for n in vv])]
    fs.extend((vv % d == 0).astype(float) for d in (2,3,4,5,6,7,8,9,10,12,15,20,25,50,100))
    x=np.column_stack(fs)
    return x-x.mean(axis=0)


def options_only(keys):
    qs=read(BASE/"exact_inputs.jsonl")
    y=np.array([keys[rowkey(q)] for q in qs])
    x=np.stack([option_features(q) for q in qs])
    wave=np.array([q["source_split"].split("/")[1] for q in qs])
    pred=np.zeros((len(qs),5))
    for held in sorted(set(wave)):
        train=wave!=held
        feature_scale=x[train].std(axis=(0,1))
        scaled=x/np.where(feature_scale>1e-9,feature_scale,1)
        xs,ys=scaled[train],y[train]
        def obj(w):
            z=xs@w
            r=softmax(z,axis=1)
            r[np.arange(len(ys)),ys]-=1
            return (np.mean(logsumexp(z,axis=1)-z[np.arange(len(ys)),ys])+.05*(w@w),
                    np.einsum("nc,ncf->f",r,xs)/len(ys)+.1*w)
        fit=minimize(obj,np.zeros(xs.shape[-1]),jac=True,method="L-BFGS-B")
        assert fit.success
        pred[~train]=softmax(scaled[~train]@fit.x,axis=1)
    return {"scope":"Post-prediction negative control only: predict from option values, no question or KEV outputs, train on opposite synthetic wave; regularized shared-coefficient softmax on fixed value-shape features.",
            "n":len(qs),"correct":int(sum(np.argmax(pred,axis=1)==y)),
            "nll":float(-np.log(pred[np.arange(len(qs)),y]).mean())}


def evaluate():
    assert sha(OUT/"blind.jsonl")==json.loads((OUT/"blind_manifest.json").read_bytes())["file"]
    qs=read(OUT/"blind.jsonl"); keys=gold(BASE/"new_labels.jsonl")
    families=sorted({q["source_split"].split("/")[0] for q in qs})
    result={"combined":evaluate_rows(qs,keys,True), "families":{}, "waves":{}, "options_only":options_only(keys)}
    for fam in families:
        result["families"][fam]=evaluate_rows([q for q in qs if q["source_split"].startswith(fam+"/")],keys,False)
    for wave in ("one","two"):
        result["waves"][wave]=evaluate_rows([q for q in qs if q["source_split"].endswith("/"+wave)],keys,True)
    save(OUT/"summary.json",result)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument("stage",choices=("freeze","predict","evaluate"))
    args=ap.parse_args();OUT.mkdir(exist_ok=True,parents=True)
    if args.stage=="freeze":
        save(OUT/"plan.json",{"script":sha(Path(__file__)), "arms":GROUPS, "comparisons":PAIRS,
                              "primary":"direct mean of original, field list, unsolved direct and inverse equations; choose largest component. No tuning even on external questions."})
    else:
        assert sha(Path(__file__))==json.loads((OUT/"plan.json").read_bytes())["script"]
        {"predict":predict,"evaluate":evaluate}[args.stage]()
