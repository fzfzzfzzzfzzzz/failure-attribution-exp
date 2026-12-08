"""Apply the three frozen training-label permutations to the auxiliary six-way classifier."""
from collections import defaultdict
import json
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from system_one_value_probe_controls import LAMBDAS, categorical
from system_one_value_probe_strict_input import OUT, STRICT
from system_one_fact_following_freeze import lines, serialize, write, digest
from system_one_fact_following_score import csv_bytes


def main():
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        run()


def run():
    dest=OUT/"controls"
    original={r["opaque_id"]:r["class_prediction"] for r in lines(dest/"predictions.jsonl")}
    feats=torch.load(OUT/"online_strict/features.pt",map_location="cpu",weights_only=True)
    perm={r["pair_id"]:r for r in lines(OUT/"fit/training_label_assignments.jsonl")}
    sets=defaultdict(list)
    for r in lines(STRICT/"all_labels.jsonl"):
        sets[r["quantity"],r["modality"]].append(r)
    rows=[]
    for (qty,mode),group in sets.items():
        tr=[r for r in group if r["split"]=="train"]
        ev=[r for r in group if r["split"]!="train"]
        def norm(rs):
            x=np.stack([feats[r["opaque_id"]]["last24"].float().numpy() for r in rs]).astype(np.float64)
            return x/np.sqrt((x*x).mean(axis=1,keepdims=True))
        x=norm(tr); z=norm(ev)
        templates=np.array([r["template_id"] for r in tr])
        results={}
        for name in ("true","shuffle101","shuffle211","shuffle307"):
            y=np.array([perm[r["pair_id"]][name] for r in tr])
            support=np.unique(y)
            cv={}
            for strength in LAMBDAS:
                errs=[]
                for template in sorted(set(templates)):
                    target=templates==template
                    pred=categorical(x[~target],y[~target],x[target],strength,support)
                    errs.append(np.mean(pred!=y[target]))
                cv[strength]=np.mean(errs)
            results[name]=categorical(x,y,z,min(LAMBDAS,key=cv.get),support)
        for i,r in enumerate(ev):
            out={k:float(pred[i]) for k,pred in results.items()}
            assert out["true"]==original[r["opaque_id"]]
            rows.append(dict(opaque_id=r["opaque_id"],quantity=qty,modality=mode,template=r["template_id"],split=r["split"],
                             truth=r["value"],predictions=out))
    write(dest/"class_shuffle_predictions.jsonl",serialize(rows))
    bins=defaultdict(list)
    for r in rows:
        for qty,template in ((r["quantity"],r["template"]),(r["quantity"],"all"),("ALL","all")):
            bins[r["split"],r["modality"],qty,template].append(r)
    stats=[]
    for (split,modality,qty,t),sample in sorted(bins.items()):
        rates={n:float(np.mean([r["predictions"][n]==r["truth"] for r in sample])) for n in results}
        stats.append(dict(split=split,modality=modality,quantity=qty,template=t,n=len(sample),**rates,
                          shuffle_mean=float(np.mean([rates[s] for s in rates if s!="true"]))))
    write(dest/"class_shuffle_summary.csv",csv_bytes(stats))
    print("Reproduced",len(rows),"true-label categorical predictions.",digest(dest/"class_shuffle_summary.csv"))


if __name__=="__main__":
    main()
