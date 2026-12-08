"""Matched five-cycle diagnostic: rotate physical positions versus printed keys."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax

from kev4b_signal_analysis import gold_table
from kev4b_three_design import OUT, dump, frozen, read, rowkey, sha


DIR=OUT/"balanced_cycles"


def summarize_views(pool,views):
    totals=np.zeros(len(pool))
    winners=[]
    for v in views:
        z=dict(zip(v["order"],v["logits"],strict=True))
        p=softmax([z[c] for c in pool])
        totals+=p
        winners.append(min(pool,key=lambda c:(-z[c],c)))
    return winners,min(pool,key=lambda c:(-totals[pool.index(c)],c))


def plan():
    DIR.mkdir(exist_ok=True)
    spec=dict(description="A secondary five-query comparison, fixed before new answers are scored. Each semantic candidate visits every physical slot with its original key, versus every key while keeping its physical slot. Compare ever changing the semantic answer, both/one/neither, and probability-averaged accumulation across the full five candidates.",
              code_sha256=sha(Path(__file__)),inference="10000 paired question bootstrap samples stratified by evaluation panel. Each question contributes one row. No fitted parameters.")
    frozen(DIR/"plan.json",dump([spec]))


def predict():
    assert read(DIR/"plan.json")[0]["code_sha256"]==sha(Path(__file__))
    records=[]
    for r in read(OUT/"new_bundles.jsonl"):
        ids=r["pool"]
        pv={tuple(v["order"]):v for v in r["permutations"]}
        fs=[pv[tuple(ids[k:]+ids[:k])] for k in range(5)]
        assert all(v["display"]==v["order"] for v in fs)
        ls=r["labels"]
        assert all(v["order"]==ids and v["display"]==ids[k:]+ids[:k] for k,v in enumerate(ls))
        assert len({tuple(v["display"]) for v in ls})==5
        pos,pm=summarize_views(ids,fs)
        letters,lm=summarize_views(ids,ls)
        assert pos[0]==letters[0]==r["a"]
        records.append(dict(dataset=r["dataset"],qid=r["qid"],group=r["group"],split=r["split"],a=r["a"],positions=pos,keys=letters,
                            position_flip=len(set(pos))>1,key_flip=len(set(letters))>1,position_answer=pm,key_answer=lm))
    assert len(records)==len({r["group"] for r in records})==192
    f=DIR/"blind.jsonl"
    frozen(f,dump(records))
    frozen(DIR/"blind.sha256",sha(f).encode())


def evaluate():
    f=DIR/"blind.jsonl"
    assert sha(f)==(DIR/"blind.sha256").read_text()
    rows=read(f)
    labels=gold_table(OUT/"labels.jsonl")
    results={}
    for ds in sorted({r["dataset"] for r in rows}):
        results[ds]={}
        for split in ("confirm","reserve","all"):
            qs=[r for r in rows if r["dataset"]==ds and (split=="all" or r["split"]==split)]
            panel=np.array([r["split"] for r in qs])
            rng=np.random.default_rng(12022026)
            ix=np.hstack([rng.choice(np.flatnonzero(panel==s),size=(10000,sum(panel==s))) for s in sorted(set(panel))])
            pf,kf=[np.array([r[k] for r in qs],int) for k in ("position_flip","key_flip")]
            po,ko,ao=[np.array([r[k]==labels[rowkey(r)] for r in qs],int) for k in ("position_answer","key_answer","a")]
            def contrast(d):
                return [float(d.mean()),*np.quantile(d[ix].mean(axis=1),[.025,.975]).tolist()]
            tab=Counter((x,y) for x,y in zip(pf,kf))
            results[ds][split]=dict(n=len(qs),neither=tab[0,0],position_only=tab[1,0],keys_only=tab[0,1],both=tab[1,1],
                    positions_trigger=int(pf.sum()),keys_trigger=int(kf.sum()),key_minus_position_trigger=contrast(kf-pf),
                    original_correct=int(ao.sum()),position_mean_correct=int(po.sum()),keys_mean_correct=int(ko.sum()),
                    key_minus_position_accuracy=contrast(ko-po),
                    keys_rescue_vs_positions=int(((ko==1)&(po==0)).sum()),keys_harm_vs_positions=int(((ko==0)&(po==1)).sum()))
    frozen(DIR/"results.json",(json.dumps(results,indent=2)+"\n").encode())


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command",choices=("plan","predict","evaluate"))
    {"plan":plan,"predict":predict,"evaluate":evaluate}[ap.parse_args().command]()
