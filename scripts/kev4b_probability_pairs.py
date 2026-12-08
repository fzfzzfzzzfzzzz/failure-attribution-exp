"""Balanced binary matchups, measured two-option confidence and five-way correction."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit, logsumexp, softmax

from kev4b_probability_design import OUT, frozen, read, rowkey, sha, dump
from kev4b_signal_analysis import gold_table, optimize


DIR=OUT/"binary"
ARMS={"base":[0], "base_pair":[0,1], "base_pair_stability":[0,1,2,3],
      "perm_model":[0,4]}
METHODS=("raw","ring","perm11","perm11_temp",*ARMS)


def features(row):
    ids=row["pool"]
    z0=np.array(row["original"]["logits"])
    assert ids==row["original"]["order"]==list("ABCDE")
    a=min(range(5),key=lambda k:(-z0[k],ids[k]))
    inc=np.zeros((5,5))
    edges=[]
    gain=np.zeros(5)
    order_sensitivity=np.zeros(5)
    perm=np.mean([softmax([dict(zip(v["order"],v["logits"]))[c] for c in ids]) for v in row["permutations"][:11]],axis=0)
    assert len(row["pairs"])==10
    for i in range(5):
        v,w=row["pairs"][2*i:2*i+2]
        l,h=v["order"]
        assert v["display"]==v["order"]==w["order"][::-1]==w["display"][::-1]
        u,t=ids.index(l),ids.index(h)
        inc[i,u],inc[i,t]=1.,-1.
        g1=float(v["logits"][0]-v["logits"][1])
        g2=float(w["logits"][1]-w["logits"][0])
        gap=(g1+g2)/2
        gain[u]+=int(min(g1,g2)>0)/2
        gain[t]+=int(max(g1,g2)<0)/2
        order_sensitivity[[u,t]]+=abs(g1-g2)/2
        edges.append(dict(u=u,t=t,measured=gap,first=g1,reverse=g2,
                          orig=float(z0[u]-z0[t]),permuted=float(np.log(perm[u]/perm[t]))))
    assert np.all(abs(inc).sum(axis=0)==2) and np.linalg.matrix_rank(inc)==4
    margins=np.array([e["measured"] for e in edges])
    # The minimum-norm solution fixes the otherwise arbitrary additive offset.
    utility=np.linalg.lstsq(inc,margins,rcond=None)[0]
    centered=z0-z0.mean()
    pz=np.log(perm)
    x=np.column_stack((centered,utility-centered,gain,order_sensitivity,pz-pz.mean()-centered))
    return dict(dataset=row["dataset"],qid=row["qid"],group=row["group"],split=row["split"],a=a,
                x=x,x0=z0,ring=utility,perm=pz,edges=edges,cycle_error=float(np.sqrt(np.mean((inc@utility-margins)**2))))


def train(qs,labels):
    target=np.array([ord(labels[rowkey(q)])-ord("A") for q in qs])
    n=len(qs)
    params={}
    for arm,cols in ARMS.items():
        x=np.stack([q["x"][:,cols] for q in qs])
        scale=x.std(axis=(0,1))
        scale=np.where(scale>1e-8,scale,1.)
        x=x/scale
        def loss(w):
            z=x@w
            delta=softmax(z,axis=1)
            delta[np.arange(n),target]-=1
            return (np.mean(logsumexp(z,axis=1)-z[np.arange(n),target])+.05*(w@w),
                    np.einsum("nk,nkf->f",delta,x)/n+.1*w)
        params[arm]=dict(scale=scale.tolist(),coef=optimize(loss,np.zeros(len(cols))))
    z=np.stack([q["perm"] for q in qs])
    def nll(logt):
        s=z/np.exp(logt)
        return np.mean(logsumexp(s,axis=1)-s[np.arange(n),target])
    result=minimize_scalar(nll,bounds=(-4,4),method="bounded")
    assert result.success
    params["perm11_temperature"]=float(np.exp(result.x))
    return params


def predict(q,pars):
    p={"raw":softmax(q["x0"]),"ring":softmax(q["ring"]),"perm11":softmax(q["perm"]),
       "perm11_temp":softmax(q["perm"]/pars["perm11_temperature"])}
    for method,cols in ARMS.items():
        m=pars[method]
        p[method]=softmax(q["x"][:,cols]/m["scale"]@m["coef"])
    return {k:q[k] for k in ("dataset","qid","group","split","a","edges","cycle_error")}|{
            "robust_wins":np.rint(2*q["x"][:,2]).astype(int).tolist(),"probs":{k:v.tolist() for k,v in p.items()}}


def resample(rows):
    rng=np.random.default_rng(12022026)
    splits=np.array([r["split"] for r in rows])
    return np.hstack([rng.choice(np.flatnonzero(splits==s),size=(10000,sum(splits==s))) for s in sorted(set(splits))])


def ci(x,ix):
    x=np.asarray(x,dtype=float)
    return [float(x.mean()),*np.quantile(x[ix].mean(axis=1),[.025,.975]).tolist()]


def score(rows,labels):
    y=np.array([ord(labels[rowkey(r)])-ord("A") for r in rows])
    n=len(y)
    original=np.array([q["a"] for q in rows])==y
    ix=resample(rows)
    methods,values={},{}
    for name in METHODS:
        p=np.array([r["probs"][name] for r in rows])
        hit=(p.argmax(axis=1)==y).astype(int)
        gold=p[np.arange(n),y]
        loss=-np.log(np.maximum(gold,1e-15))
        brier=np.square(p-np.eye(5)[y]).sum(axis=1)
        methods[name]=dict(n=n,correct=int(hit.sum()),rescued=int(sum((~original)&(hit==1))),
                           harmed=int(sum(original&(hit==0))),nll=float(loss.mean()),brier=float(brier.mean()))
        values[name]=(hit,loss,brier)
    comparisons={}
    for method,ref in (("base_pair","base"),("base_pair_stability","base_pair"),("base_pair","raw"),("base_pair","perm11_temp"),
                       ("base_pair","perm_model"),("base_pair_stability","perm11"),("ring","raw"),("base_pair","perm11")):
        comparisons[f"{method} minus {ref}"]={m:ci(x-z,ix) for m,x,z in zip(("accuracy","nll","brier"),values[method],values[ref])}
    edge_summary={}
    arrays={}
    for m in ("orig","measured","permuted"):
        question_loss,question_hits=[],[]
        for q,label in zip(rows,y):
            ed=[e[m]*(1 if e["u"]==label else -1) for e in q["edges"] if label in (e["u"],e["t"])]
            assert len(ed)==2
            question_loss.append(float(np.mean(np.logaddexp(0,-np.array(ed)))))
            question_hits.append(float(np.mean([1 if x>0 else .5 if x==0 else 0 for x in ed])))
        arrays[m]=np.array(question_loss),np.array(question_hits)
        edge_summary[m]=dict(eligible_edges=2*n,nll=float(np.mean(question_loss)),accuracy=float(np.mean(question_hits)))
    for ref in ("orig","permuted"):
        edge_summary["measured minus "+ref]={k:ci(x-z,ix) for k,x,z in zip(("nll","accuracy"),arrays["measured"],arrays[ref])}
    bins={}
    for wins in (0,1,2):
        exposure=np.array([sum(c==wins for c in r["robust_wins"]) for r in rows])
        hit=np.array([r["robust_wins"][yy]==wins for r,yy in zip(rows,y)])
        den=exposure[ix].sum(axis=1)
        rr=hit[ix].sum(axis=1)[den>0]/den[den>0]
        bins[str(wins)]=dict(candidates=int(exposure.sum()),correct=int(hit.sum()),
                            rate=float(hit.sum()/exposure.sum()) if exposure.sum() else None,
                            ci95=np.quantile(rr,[.025,.975]).tolist() if len(rr) else None)
    flips=sum(int(e["first"]*e["reverse"]<0) for q in rows for e in q["edges"])
    return dict(n=n,methods=methods,comparisons=comparisons,gold_containing_edges=edge_summary,consistent_opponents_beaten=bins,
                strict_order_flips=flips,total_edges=5*n,mean_ring_fit_residual=float(np.mean([r["cycle_error"] for r in rows])))


def main(action):
    DIR.mkdir(exist_ok=True,parents=True)
    if action=="plan":
        frozen(DIR/"plan.json",dump([dict(arms=ARMS,code_sha256=sha(Path(__file__)),L2=.1,
                rule="rank 5 candidates using least-squares utilities from the 5 matched ring log odds, test incremental utility minus original; compare against calibrated 11 full means and the identical L2 framework replacing pair residual by eleven-permutation log-mean residual. Gold-containing binary edges are a conditional diagnostic, with 2 per question.")]))
        return
    assert read(DIR/"plan.json")[0]["code_sha256"]==sha(Path(__file__))
    if action=="fit":
        qs=[features(r) for r in read(OUT/"old_bundles.jsonl")]
        labels=gold_table(OUT/"old_labels.jsonl")
        assert len(qs)==len(labels)==424 and len({q["group"] for q in qs})==424
        pars={ds:train([q for q in qs if q["dataset"]==ds],labels) for ds in sorted({q["dataset"] for q in qs})}
        frozen(DIR/"model.json",dump([pars]))
    elif action=="predict":
        pars=read(DIR/"model.json")[0]
        qs=[features(r) for r in read(OUT/"new_bundles.jsonl")]
        assert len(qs)==len({q["group"] for q in qs})==278
        out=[predict(q,pars[q["dataset"]]) for q in qs]
        frozen(DIR/"blind.jsonl",dump(out))
        frozen(DIR/"blind.sha256",sha(DIR/"blind.jsonl").encode())
    else:
        assert (DIR/"blind.sha256").read_text()==sha(DIR/"blind.jsonl")
        qs=read(DIR/"blind.jsonl")
        labels=gold_table(OUT/"labels.jsonl")
        assert {rowkey(q) for q in qs}==set(labels)
        summary={}
        for ds in sorted({q["dataset"] for q in qs}):
            summary[ds]={}
            for s in ("confirm","reserve","main","external"):
                selected=[q for q in qs if q["dataset"]==ds and (q["split"]==s or (s=="main" and q["split"] in ("confirm","reserve")))]
                if selected:
                    summary[ds][s]=score(selected,labels)
        frozen(DIR/"summary.json",(json.dumps(summary,indent=2)+"\n").encode())
    print(action,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=("plan","fit","predict","evaluate"))
    main(ap.parse_args().action)
