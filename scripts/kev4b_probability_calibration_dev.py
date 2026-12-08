"""Group-held-out historical reference for the fixed original-answer risk models."""
from collections import defaultdict
import hashlib
import json

import numpy as np
from scipy.special import expit

from kev4b_probability_calibration import (DIR,OUT,METHODS,TASKS,WIDTH,collect,fit_model,frozen,jsbytes,
                                           load_gold,metrics,read,rowkey,sha)


def main():
    rows=sorted(map(collect,read(OUT/"old_bundles.jsonl")),key=rowkey)
    keys=load_gold(OUT/"old_labels.jsonl")
    out={}
    for ds in TASKS:
        qs=[r for r in rows if r["dataset"]==ds]
        y=np.array([r["pool"][r["a"]]!=keys[rowkey(r)] for r in qs],int)
        folds=np.full(len(qs),-1)
        source=defaultdict(list)
        for i,r in enumerate(qs):
            source[r["source_split"]].append(i)
        for indices in source.values():
            def order(i):
                return hashlib.sha256(("calibration-old-oof-v1"+qs[i]["group"]).encode()).hexdigest()
            for j,i in enumerate(sorted(indices,key=order)):
                folds[i]=j%5
        predicted={m:np.full(len(qs),np.nan) for m in METHODS}
        for k in range(5):
            tr,te=np.flatnonzero(folds!=k),np.flatnonzero(folds==k)
            train=[qs[i] for i in tr]
            for method in METHODS:
                cfg=fit_model(train,y[tr],method)
                x=np.array([qs[i]["features"][:WIDTH[method]] for i in te])
                z=(x-cfg["mu"])/cfg["sd"]
                predicted[method][te]=expit(np.column_stack([np.ones(len(te)),z])@cfg["coef"])
        predicted["raw"]=np.array([1-r["original_p"][r["a"]] for r in qs])
        predicted["orthogonal"]=np.array([1-r["orthogonal_mean_p"][r["a"]] for r in qs])
        metric={}
        for m,p in predicted.items():
            assert np.isfinite(p).all()
            metric[m]={name:float(v[0]) for name,v in metrics(p,y,np.ones((1,len(qs)),int)).items()}
        high=predicted["raw"]<=.10
        unstable=np.array([r["features"][4]<1 for r in qs])
        cross={}
        for band,flag in (("ge90",high),("lt90",~high)):
            for state,m in (("unstable",unstable),("stable",~unstable)):
                eligible=flag&m
                cross[band+"_"+state]=dict(n=int(eligible.sum()),errors=int(y[eligible].sum()))
        out[ds]=dict(n=len(qs),original_errors=int(y.sum()),metrics=metric,high_confidence_cells=cross)
    frozen(DIR/"development_oof.json",jsbytes(dict(folds="5 rank-hash folds among groups within task and upstream split; out-of-fold estimates, no model selection",results=out,
                                               bundle_sha256=sha(OUT/"old_bundles.jsonl"))))
    print(json.dumps(out,ensure_ascii=False))


if __name__=="__main__":
    main()
