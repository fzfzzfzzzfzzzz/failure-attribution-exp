"""Descriptive variable-menu check on the 40 historical Who&When questions."""
import json
import numpy as np
from scipy.special import softmax

from kev4b_probability_design import OUT, frozen, read, rowkey
from kev4b_signal_design import OLD
from kev4b_signal_analysis import auc, gold_table


def main():
    labels=gold_table(OLD/"labels.jsonl")
    rows=[r for r in read(OLD/"responses.jsonl") if r["model"]=="native" and r["condition"]=="full" and r["dataset"]=="Who&When"]
    assert len(rows)==len({rowkey(r) for r in rows})==40
    answer,pmax,pgold,n=[],[],[],[]
    for r in rows:
        v=r["full"][0]
        ids=v["order"]
        assert r["pool"]==ids
        p=softmax(v["logits"])
        first=min(range(len(p)),key=lambda i:(-p[i],ids[i]))
        y=ids.index(labels[rowkey(r)])
        answer.append(first==y); pmax.append(p[first]); pgold.append(p[y]); n.append(len(p))
    pmax,ok,pgold,n=map(np.asarray,(pmax,answer,pgold,n))
    def summarize(keep):
        return {"n":int(keep.sum()),"correct":int(ok[keep].sum()),"mean_confidence":float(pmax[keep].mean()) if keep.any() else None}
    result=dict(cohort="retrospective only, already assessed; not pooled with the new five-way trials",
                overall=summarize(n>0),minimum_pool=int(n.min()),maximum_pool=int(n.max()),
                uniform_accuracy=float((1/n).mean()),raw_gold_nll=float(-np.log(pgold).mean()),uniform_gold_nll=float(np.log(n).mean()),
                confidence_correct_auc=auc(pmax,ok),p90=summarize(pmax>=.9),p60_to_90=summarize((pmax>=.6)&(pmax<.9)),
                below60=summarize(pmax<.6))
    frozen(OUT/"historical_who.json",(json.dumps(result,indent=2)+"\n").encode())
    print(result)


if __name__=="__main__":
    main()
