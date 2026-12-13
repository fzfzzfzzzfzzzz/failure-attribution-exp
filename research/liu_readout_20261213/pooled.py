"""Descriptive four-selector mean. Resample original task groups, not the 536 menus."""
from collections import Counter, defaultdict
import csv
import json

import numpy as np
from evaluate import ARMS, METHODS, SEED, REPEATS, HERE

RUN=HERE/"run"


def pooled():
    with (RUN/"cases.csv").open(encoding="utf-8-sig") as f:
        rows=[r for r in csv.DictReader(f) if r["arm"]!="full"]
    assignments=defaultdict(list)
    traces=defaultdict(list)
    for r in rows:
        assignments[r["group"]].append(r)
        traces[r["qid"]].append(r)
    assert len(rows)==536 and len(assignments)==124 and len(traces)==134
    assert all(sorted(r["arm"] for r in group)==sorted(ARMS[1:]) for group in traces.values())
    draw=np.random.default_rng(SEED).integers(len(assignments),size=(REPEATS,len(assignments)))
    sizes=np.array([len(g) for g in assignments.values()])
    obs=sizes[draw].sum(1)
    def diff(r,m):
        return int(r["ours"]==r["gold"])-int(r[m]==r["gold"])
    records=[]
    for name in METHODS:
        scores=np.array([sum(diff(r,name) for r in g) for g in assignments.values()])
        lo,hi=np.quantile(100*scores[draw].sum(1)/obs,[.025,.975])
        per_trace={q:sum(diff(r,name) for r in group) for q,group in traces.items()}
        hit=sum(r[name]==r["gold"] for r in rows)
        gl=Counter(diff(r,name) for r in rows)
        assert gl[1]-gl[-1]==sum(scores)
        records.append(dict(method=name,correct=hit,n=len(rows),accuracy_pct=round(100*hit/len(rows),4),
                            gain=gl[1],loss=gl[-1],ours_minus_method_pp=round(100*float(scores.sum())/len(rows),4),
                            low_pp=round(float(lo),4),high_pp=round(float(hi),4),
                            positive_traces=sum(x>0 for x in per_trace.values()),
                            negative_traces=sum(x<0 for x in per_trace.values())))
        if name=="tree_C":
            print("tree_C nonzero trace contributions",{q:d for q,d in per_trace.items() if d})
    with (RUN/"pooled.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    for x in records:
        print(*x.values())


if __name__=="__main__":
    pooled()
