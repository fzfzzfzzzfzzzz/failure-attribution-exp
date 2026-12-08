"""Post-hoc dev-only one-step lookup using raw syntax and training state labels."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import re


def lines(p):
    return [json.loads(s) for s in p.read_bytes().splitlines() if s]


def triple(q):
    init,first=q["operation_lines"][:2]
    a=re.fullmatch(r"[A-Za-z]+ = (\d+)\.",init)
    b=re.fullmatch(r"[A-Za-z]+ = \([A-Za-z]+ ([-+*]) (\d+)\) mod 10\.",first)
    assert a and b
    return int(a[1]),b[1],int(b[2])


def majority(counter):
    return min(counter,key=lambda k:(-counter[k],k))


def main():
    d=Path(__file__).resolve().parents[1]/"results/system_one_d123_20261202"
    train=lines(d/"train.jsonl")
    y={r["qid"]:r["state_values"][0] for r in lines(d/"labels/train.jsonl")}
    table=defaultdict(Counter)
    freq=Counter()
    for r in train:
        z=y[r["qid"]]
        table[triple(r)][z]+=1
        freq[z]+=1
    fallback=majority(freq)
    dev=lines(d/"dev.jsonl")
    assert len(train)==960 and len(dev)==128
    assert set(y).isdisjoint(r["qid"] for r in dev)
    rows=[]
    for r in dev:
        t=triple(r)
        seen=t in table
        pred=majority(table[t]) if seen else fallback
        rows.append(dict(qid=r["qid"],triple=t,seen=seen,prediction=pred))
    labels={r["qid"]:r["state_values"][0] for r in lines(d/"labels/dev.jsonl")}
    for r in rows:
        r["reference"]=labels[r["qid"]]
    score=dict(split="dev only",post_hoc=True,n_train=len(train),distinct_train_triples=len(table),
               contradictory_train_triples=sum(len(v)>1 for v in table.values()),fallback_label=fallback,
               fallback_rule="global training majority; smallest digit for ties",
               n_dev=len(dev),covered=sum(r["seen"] for r in rows),
               covered_correct=sum(r["seen"] and r["prediction"]==r["reference"] for r in rows),
               unseen_correct=sum(not r["seen"] and r["prediction"]==r["reference"] for r in rows),
               correct=sum(r["prediction"]==r["reference"] for r in rows))
    (d/"d1/dev_lookup.json").write_text(json.dumps(score,indent=2)+"\n",encoding="utf8")
    (d/"d1/dev_lookup.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows),encoding="utf8")


if __name__=="__main__":
    main()
