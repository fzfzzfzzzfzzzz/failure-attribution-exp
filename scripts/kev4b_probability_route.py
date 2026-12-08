"""Estimate the value of allocating five extra queries to questions that change answers."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax

from kev4b_probability_design import OUT, read, dump, frozen, rowkey, sha
from kev4b_probability_pairs import resample, ci
from kev4b_signal_analysis import gold_table


DIR=OUT/"routing"


def sig(v):
    return tuple(v["order"]),tuple(v["display"])


def predict(r):
    pool=r["pool"]
    first=r["positions"]
    first_keys={sig(v) for v in first}
    assert len(first)==len(first_keys)==5
    def probs(v):
        m=dict(zip(v["order"],v["logits"],strict=True))
        return softmax([m[c] for c in pool])
    small=np.stack([probs(v) for v in first])
    # Break any score ties by canonical semantic identity as in the other assays.
    trigger=len(set(np.argmax(small,axis=1)))>1
    record={k:r[k] for k in ("dataset","qid","group","split","pool")}
    record.update(trigger=trigger,start5=small.mean(axis=0).tolist())
    for arm,source in (("position","permutations"),("mixed","orthogonal")):
        extra=[v for v in r[source] if sig(v) not in first_keys][:5]
        assert len(extra)==5 and len({sig(v) for v in first+extra})==10
        p=(small.sum(axis=0)+np.sum([probs(v) for v in extra],axis=0))/10
        record[arm+"_extra"]=[dict(order=v["order"],display=v["display"]) for v in extra]
        record[arm+"_always"]=p.tolist()
        record[arm+"_routed"]=p.tolist() if trigger else record["start5"]
    return record


def assess(rows,labels):
    ix=resample(rows)
    n=len(rows)
    y=np.array([r["pool"].index(labels[rowkey(r)]) for r in rows])
    route=np.array([r["trigger"] for r in rows])
    def measurements(method):
        p=np.array([r[method] for r in rows])
        return (p.argmax(axis=1)==y).astype(int),-np.log(np.maximum(p[np.arange(n),y],1e-15))
    hit5,nll5=measurements("start5")
    fits={}
    for m in ("start5","position_always","position_routed","mixed_always","mixed_routed"):
        hit,loss=measurements(m)
        fits[m]=dict(correct=int(hit.sum()),nll=float(loss.mean()),
                     rescued_vs_5=int(((hit==1)&(hit5==0)).sum()),harmed_vs_5=int(((hit==0)&(hit5==1)).sum()),
                     delta_accuracy_vs_5=ci(hit-hit5,ix),delta_nll_vs_5=ci(loss-nll5,ix),
                     mean_queries=5. if m=="start5" else float(5+5*route.mean()) if m.endswith("_routed") else 10.)
    extras={}
    panel=np.array([r["split"] for r in rows])
    for arm in ("position","mixed"):
        hit,loss=measurements(arm+"_always")
        d=hit-hit5
        random_delta=0.
        boot_delta=np.zeros(len(ix))
        start=0
        for s in sorted(set(panel)):
            mask=panel==s
            size=int(mask.sum())
            random_delta+=size/n*route[mask].mean()*d[mask].mean()
            block=ix[:,start:start+size]
            assert np.all(panel[block]==s)
            boot_delta+=size/n*route[block].mean(axis=1)*d[block].mean(axis=1)
            start+=size
        samebudget=route*d
        extras[arm]=dict(always_ten_gain_on_flagged=int(d[route].sum()),always_ten_gain_on_stable=int(d[~route].sum()),
                         random_allocation_expected_correct=float(hit5.sum()+n*random_delta),
                         routed_minus_same_budget_random_accuracy=[float(samebudget.mean()-random_delta),
                              *np.quantile(samebudget[ix].mean(axis=1)-boot_delta,[.025,.975]).tolist()])
    return dict(n=n,flagged=int(route.sum()),stable=int((~route).sum()),first5_errors_flagged=int((1-hit5)[route].sum()),
                first5_errors_stable=int((1-hit5)[~route].sum()),methods=fits,allocation=extras)


def main(action):
    DIR.mkdir(parents=True,exist_ok=True)
    if action=="plan":
        frozen(DIR/"plan.json",dump([dict(source=sha(Path(__file__)),gating="Use 5 pure cyclic positions; if any semantic winner differs, run 5 new unique menus. Use the same flag for both arms. Both first-stage predictions and ten-menu predictions are arithmetic means across content-aligned probabilities.",
            controls="Fixed 5 baseline, fixed 10 pure or mixed-format menus, and expected value of spending the same number of expansions uniform-randomly within each dataset/panel. Recompute the number flagged and expected random gain within each paired bootstrap draw. No training/tuning. This is a policy replay over precomputed counterfactual queries.")]))
    elif action=="predict":
        assert read(DIR/"plan.json")[0]["source"]==sha(Path(__file__))
        out=[predict(r) for r in read(OUT/"new_bundles.jsonl")]
        assert len(out)==len({r["group"] for r in out})==278
        frozen(DIR/"blind.jsonl",dump(out))
        frozen(DIR/"blind.sha256",sha(DIR/"blind.jsonl").encode())
    else:
        assert (DIR/"blind.sha256").read_text()==sha(DIR/"blind.jsonl")
        qs=read(DIR/"blind.jsonl")
        labels=gold_table(OUT/"labels.jsonl")
        summary={}
        for ds in sorted({q["dataset"] for q in qs}):
            summary[ds]={}
            for s in ("confirm","reserve","main","external"):
                rs=[r for r in qs if r["dataset"]==ds and (r["split"]==s or (s=="main" and r["split"] in ("confirm","reserve")))]
                if rs:
                    summary[ds][s]=assess(rs,labels)
        frozen(DIR/"summary.json",(json.dumps(summary,indent=2)+"\n").encode())
    print(action,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=("plan","predict","evaluate"))
    main(ap.parse_args().action)
