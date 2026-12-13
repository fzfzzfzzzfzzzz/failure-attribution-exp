"""Cross-check the A tables directly against raw choices and logits, without importing their scorer."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results/pruning_abcd_20261213/A"


def lines(path):
    return [json.loads(r) for r in path.read_bytes().splitlines()]


def table(path):
    with path.open(encoding="utf-8",newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    folder=OUT/"analysis"
    subjects={r["qid"]:r["eligible"] for r in lines(OUT/"public_inputs.jsonl")}
    expected={r["id"]:r["gold_ids"][0] for r in lines(ROOT/"results/kev_original_8k_deletion/pilot_labels.jsonl")}
    assert set(subjects)==set(expected) and len(subjects)==134
    preds={}
    for r in lines(OUT/"kev4/predictions.jsonl"):
        preds[r["qid"],tuple(r["order"])]=dict(zip(r["order"],r["logits"],strict=True))
    responses={(r["qid"],int(r["depth"])):r for path in OUT.glob("round_*.jsonl") for r in lines(path)}
    paired={(r["qid"],r["arm"]):r for r in table(folder/"paired.csv")}
    terminal={r["qid"]:r for r in table(folder/"terminal.csv")}
    assert len(paired)==402 and len(terminal)==134
    stats={arm:Counter() for arm in ["binary","topk","random"]}
    cases=[]
    seen=set()
    for i,orders in subjects.items():
        current=orders
        depth=0
        while len(current)>1:
            depth+=1
            r=responses[i,depth]
            seen.add((i,depth))
            assert r["order"]==current
            text=r["response"].lower()
            front="upper half" in text or "lower half" not in text
            h=-(-len(current)//2)
            current=current[:h] if front else current[h:]
            if depth==1:
                first=current
        assert current==[terminal[i]["terminal"]] and int(terminal[i]["depth"])==depth
        assert terminal[i]["gold"]==expected[i]
        old=preds[i,tuple(orders)]
        rank=sorted(orders,key=lambda sid:-old[sid])
        k=len(first)
        fixed=sorted(orders,key=lambda sid:hashlib.sha256(("who-pruning-20261210-v1|"+i+"|"+sid).encode()).digest())
        for arm,keep in [("binary",first),("topk",rank[:k]),("random",fixed[:k])]:
            sel=[s for s in orders if s in keep]
            short=preds[i,tuple(sel)]
            a,b,c=rank[0],next(s for s in rank if s in sel),max(short,key=short.get)
            gold=expected[i]
            pair=paired[i,arm]
            assert (a,b,c)==(pair["a"],pair["b"],pair["c"]) and sel==json.loads(pair["order"])
            hit=stats[arm]
            hit["gold_retained"]+=gold in sel
            hit["retained_gold_harm_n"]+=a==gold and gold in sel
            hit["retained_gold_harm_events"]+=a==gold and gold in sel and c!=gold
            for name,value in zip("abc",(a,b,c),strict=True):
                hit[name+"_correct"]+=value==gold
            for name,left,right in [("ab",a,b),("bc",b,c),("ac",a,c)]:
                hit[name+"_gain"]+=left!=gold==right
                hit[name+"_harm"]+=left==gold!=right
                hit[name+"_wrong_switch"]+=left!=right and gold not in (left,right)
            if arm=="binary" and b!=c:
                cases.append(dict(qid=i,gold=gold,order=json.dumps(sel),a=a,b=b,c=c,
                                  original_retained=a in sel,gold_retained=gold in sel,
                                  before_b_minus_c=old[b]-old[c],after_b_minus_c=short[b]-short[c],
                                  strict_reversal=old[b]>old[c] and short[c]>short[b]))
    assert seen==set(responses)
    for row in table(folder/"summary.csv"):
        for name,value in stats[row["arm"]].items():
            assert int(row[name])==value,(name,row["arm"],value)
    hits=sum(expected[i]==t["terminal"] for i,t in terminal.items())
    assert hits==json.loads((folder/"terminal_summary.json").read_bytes())["correct"]
    if cases:
        with (folder/"binary_reversals.csv").open("w",encoding="utf-8",newline="") as out:
            writer=csv.DictWriter(out,fieldnames=list(cases[0]))
            writer.writeheader()
            writer.writerows(cases)
    summary=dict(traces=len(subjects),replayed_rounds=len(seen),terminal_correct=hits,
                 bc_changes=len(cases),strict_reversals=sum(c["strict_reversal"] for c in cases),
                 verified_counts=stats)
    (folder/"independent_check.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(summary))


if __name__=="__main__":
    main()
