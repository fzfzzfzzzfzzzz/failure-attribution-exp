"""Fivefold grouped historical check of the fixed probability and binary readouts."""
import json
from collections import defaultdict

import numpy as np
from scipy.special import softmax

import kev4b_probability_model as menu
import kev4b_probability_pairs as pair
from kev4b_probability_design import OUT, read, rowkey, frozen, signature
from kev4b_signal_analysis import gold_table


def main():
    data=read(OUT/"old_bundles.jsonl")
    labels=gold_table(OUT/"old_labels.jsonl")
    out={}
    for ds in sorted({q["dataset"] for q in data}):
        raw=[q for q in data if q["dataset"]==ds]
        assert len(raw)==len({q["group"] for q in raw})==212
        folds=np.zeros(len(raw),int)
        # Stratification uses source and hash only, independent of labels and predictions.
        for source in sorted({q["source_split"] for q in raw}):
            idx=sorted((i for i,r in enumerate(raw) if r["source_split"]==source),
                       key=lambda i:signature("probability-old-oof-v1",ds,raw[i]["group"]))
            for offset,i in enumerate(idx):
                folds[i]=offset%5
        q=list(map(menu.represent,raw))
        b=list(map(pair.features,raw))
        y=np.array([r["pool"].index(labels[rowkey(r)]) for r in raw])
        preds=defaultdict(lambda:np.full((len(y),5),np.nan))
        for f in range(5):
            train_idx=np.flatnonzero(folds!=f); val_idx=np.flatnonzero(folds==f)
            train=[q[i] for i in train_idx]
            val=[q[i] for i in val_idx]
            for v in menu.VIEWS:
                pm=np.array([r["direct"][v] for r in val])
                temp=menu.fit_temp(np.array([r["direct"][v] for r in train]),y[train_idx])
                preds[v][val_idx]=pm
                preds["temp_"+v][val_idx]=softmax(np.log(pm)/temp,axis=1)
            for method in menu.FEATURES:
                m=menu.fit_listwise(menu.matrix(train,method),y[train_idx])
                preds[method][val_idx]=softmax((menu.matrix(val,method)/m["scale"])@m["w"],axis=1)
            bm=pair.train([b[i] for i in train_idx],labels)
            for i in val_idx:
                probabilities=pair.predict(b[i],bm)["probs"]
                for name,p in probabilities.items():
                    preds["binary_"+name][i]=p
        out[ds]={}
        for name,p in preds.items():
            assert np.isfinite(p).all()
            hit=p.argmax(axis=1)==y
            out[ds][name]=dict(n=len(y),correct=int(hit.sum()),
                nll=float(-np.log(p[np.arange(len(y)),y].clip(min=1e-15)).mean()),
                brier=float(np.square(p-np.eye(5)[y]).sum(axis=1).mean()))
    frozen(OUT/"development_oof.json",(json.dumps(out,indent=2)+"\n").encode())
    for ds,v in out.items():
        print(ds,{k:(v[k]["correct"],round(v[k]["nll"],3)) for k in ("original","temp_original","temp_orth10","orth10_mean_model","orth10_vote_model","temp_perm10","binary_ring","binary_base_pair")})


if __name__=="__main__":
    main()
