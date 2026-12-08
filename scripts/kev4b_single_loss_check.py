"""Post-hoc check of one retained-winner deletion feature on the existing held-out panels."""
import json

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata

from kev4b_signal_analysis import L2, features, gold_table, optimize
from kev4b_signal_design import OLD, OUT, frozen, read, rowkey


def prepare(part):
    labels=gold_table((OLD if part=="old" else OUT)/"labels.jsonl")
    rows=[]
    for r in read(OUT/f"{part}_bundles.jsonl"):
        q=features(r)
        v=q["blocks"]["D"][0]
        x=[v[k] for k in ("top2_gap","entropy","full_A_loses","full_A_margin_sd","present_A_loses")]
        rows.append((r["dataset"],r["split"],x,q["ids"][q["A"]]!=labels[rowkey(q)]))
    return rows


def fit(train, error, test):
    mu,sd=train.mean(axis=0),train.std(axis=0)
    scale=np.where(sd>1e-8,sd,1.)
    x=(train-mu)/scale
    def objective(w):
        z=x@w[:-1]+w[-1]
        d=expit(z)-error
        return (np.mean(np.logaddexp(0,z)-error*z)+L2/2*(w[:-1]@w[:-1])+.0005*w[-1]**2,
                np.r_[x.T@d/len(x)+L2*w[:-1],d.mean()+.001*w[-1]])
    w=np.array(optimize(objective,np.zeros(train.shape[1]+1)))
    return expit((test-mu)/scale@w[:-1]+w[-1])


def auc(p,y):
    n=int(y.sum())
    return float((rankdata(p)[y].sum()-n*(n+1)/2)/(n*(len(y)-n)))


def main():
    old,new=prepare("old"),prepare("new")
    output={}
    for ds in sorted({r[0] for r in new}):
        sets=[[r for r in rows if r[0]==ds] for rows in (old,new)]
        (xo,yo),(xn,yn)=[(np.array([r[2] for r in rs]),np.array([r[3] for r in rs])) for rs in sets]
        assert len(xo)==116 and len(xn)==96
        splits=np.array([r[1] for r in sets[1]])
        rng=np.random.default_rng(20261201)
        ix=np.hstack([rng.choice(np.flatnonzero(splits==s),size=(10000,sum(splits==s))) for s in ("confirm","reserve")])
        out={}
        loss={}
        for key,cols in (("base",[0,1]),("base_loss",[0,1,4]),("perm",[0,1,2,3]),("perm_loss",[0,1,2,3,4])):
            p=fit(xo[:,cols],yo,xn[:,cols])
            loss[key]=-np.log(np.where(yn,p,1-p))
            out[key]={"risk_nll":float(loss[key].mean()),"risk_auc":auc(p,yn)}
        for ref in ("base","perm"):
            d=loss[ref+"_loss"]-loss[ref]
            out[ref+"_increment"]={"nll_delta":float(d.mean()),"ci95":np.quantile(d[ix].mean(axis=1),[.025,.975]).tolist(),
                                  "split_delta":{s:float(d[splits==s].mean()) for s in set(splits)}}
        output[ds]=out
    raw=(json.dumps(output,ensure_ascii=False,indent=2,sort_keys=True)+"\n").encode()
    frozen(OUT/"single_loss_posthoc.json",raw)
    print(raw.decode())


if __name__=="__main__":
    main()
