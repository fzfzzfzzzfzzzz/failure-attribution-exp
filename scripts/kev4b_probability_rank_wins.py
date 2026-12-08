"""Post-hoc fixed-rank table for bidirectional wins on the five-option matchup ring."""
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.special import softmax

from kev4b_probability_design import OUT,frozen,read,rowkey,sha
from kev4b_signal_analysis import gold_table


def candidates(row):
    ids=row["pool"]
    z=dict(zip(row["original"]["order"],row["original"]["logits"],strict=True))
    ranked=sorted(ids,key=lambda i:(-z[i],i))
    p=softmax([z[i] for i in ranked])
    wins=Counter()
    seen=Counter()
    edges=set()
    pairs=row["pairs"]
    assert len(pairs)==10
    for v,w in zip(pairs[::2],pairs[1::2],strict=True):
        a,b=v["order"]
        assert w["order"]==[b,a] and v["display"]==v["order"] and w["display"]==w["order"]
        edge=tuple(sorted((a,b)))
        assert edge not in edges
        edges.add(edge)
        seen.update((a,b))
        for candidate,opponent in ((a,b),(b,a)):
            scores=[dict(zip(x["order"],x["logits"],strict=True)) for x in (v,w)]
            wins[candidate]+=all(s[candidate]>s[opponent] for s in scores)
    assert len(edges)==5 and set(seen)==set(ids) and set(seen.values())=={2}
    return [{"id":i,"rank":k,"p":float(prob),"wins":wins[i]} for k,(i,prob) in enumerate(zip(ranked,p,strict=True),1)]


def main():
    d=OUT/"binary"
    blind=read(d/"blind.jsonl")
    assert sha(d/"blind.jsonl")== (d/"blind.sha256").read_text().strip()
    archived={rowkey(r):r for r in blind}
    ref=json.loads((d/"summary.json").read_bytes())
    labels=gold_table(OUT/"labels.jsonl")
    data={}
    for r in read(OUT/"new_bundles.jsonl"):
        key=rowkey(r)
        rows=candidates(r)
        by_id={v["id"]:v for v in rows}
        assert [by_id[i]["wins"] for i in r["pool"]]==archived[key]["robust_wins"]
        assert all(np.isclose(by_id[i]["p"],p,atol=1e-14,rtol=1e-13) for i,p in zip(r["pool"],archived[key]["probs"]["raw"],strict=True))
        data[key]=(r["split"],[(v,labels[key]==v["id"]) for v in rows])
    assert len(data)==len(archived)==len(labels)==278
    result={}
    for ds,panels in ref.items():
        result[ds]={}
        for split,existing in panels.items():
            sample=[v for (source,_),(stage,entry) in data.items() if ds==source and
                    (stage in ("confirm","reserve") if split=="main" else stage==split) for v in entry]
            result[ds][split]={}
            for name,ranks in [(str(i),[i]) for i in range(1,6)]+[("3-5",[3,4,5]),("all",[1,2,3,4,5])]:
                grouped={}
                for wins in range(3):
                    cell=[(v["p"],hit) for v,hit in sample if v["rank"] in ranks and v["wins"]==wins]
                    n=len(cell)
                    count=sum(hit for _,hit in cell)
                    grouped[str(wins)]=dict(correct=count,candidates=n,rate=count/n if n else None,
                            mean_original_p=float(np.mean([p for p,_ in cell])) if n else None)
                    if name=="all":
                        parent=existing["consistent_opponents_beaten"][str(wins)]
                        assert count==parent["correct"] and n==parent["candidates"]
                result[ds][split][name]=grouped
    output=dict(description="Descriptive after scoring. Rank is fixed by original five-way logits, resolving ties by semantic ID. Each ring opponent counts only if beaten strictly in both presentation orders. Rows report gold options/candidates and average original probability in the cell.",
                verified="Item-level wins reproduce the frozen blind records. All-rank cell counts reproduce every dataset and split in binary/summary.json.",
                code_sha256=sha(Path(__file__)),summary_sha256=sha(d/"summary.json"),results=result)
    frozen(d/"rank_wins.json",(json.dumps(output,ensure_ascii=False,allow_nan=False,indent=2)+"\n").encode())
    for ds,ss in result.items():
        for s,tab in ss.items():
            if s in ("main","external"):
                print(ds,s,{k:[(c["correct"],c["candidates"],round(c["mean_original_p"],3) if c["candidates"] else None) for c in tab[k].values()] for k in ("1","2","3-5")})


if __name__=="__main__":
    main()
