"""Rerun only the actual two views, with no control examples in the same batch."""
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean,median

from collect import RUN, sha, read, write, odds
from evaluate import score,load_archive


PAIR=RUN/"pair"


def prepare():
    PAIR.mkdir(exist_ok=True)
    assert not list(PAIR.glob("part*.json*"))
    protocol=json.loads((RUN/"protocol.json").read_bytes())
    rows=read(RUN/"requests.jsonl",protocol["requests_sha256"])
    paired=[{**r,"states":r["states"][:2]} for r in rows if len(r["states"])==4]
    assert len(paired)==protocol["ww"]
    write(PAIR/"requests.jsonl",paired)
    protocol.update(n=len(paired),field=0,requests_sha256=sha(PAIR/"requests.jsonl"),
                    parent=sha(RUN/"protocol.json"),purpose="Two-view batch numerical replication and direct timing")
    (PAIR/"protocol.json").write_bytes((json.dumps(protocol,indent=2)+"\n").encode())
    print(len(paired),protocol["requests_sha256"])


def compare():
    p=json.loads((PAIR/"protocol.json").read_bytes())
    assert p["parent"]==sha(RUN/"protocol.json")
    req=read(PAIR/"requests.jsonl",p["requests_sha256"])
    ref=read(RUN/"residuals.jsonl",json.loads((RUN/"collection.json").read_bytes())["residuals_sha256"])
    assert len(req)==len(ref)==p["n"]
    original=read(RUN/"requests.jsonl",json.loads((RUN/"protocol.json").read_bytes())["requests_sha256"])
    for r,o,x in zip(req,original[:len(req)],ref,strict=True):
        assert r["id"]==o["id"]==x["id"] and r["states"]==o["states"][:2]
    scored={}
    parts=sorted(PAIR.glob("part??.json"))
    ordered=sorted(req,key=lambda x:-x["state_tokens"])
    for i,f in enumerate(parts):
        m=json.loads(f.read_bytes())
        h=m["identity"]
        assert h["protocol"]==sha(PAIR/"protocol.json") and h["runner"]==p["runner_sha256"]
        assert all(h["model"][k]==v for k,v in p["checkpoint"].items())
        assert h["shards"]==len(parts) and h["index"]==i
        items=read(f.with_suffix(".jsonl"),m["sha256"])
        for r,o in zip(ordered[i::len(parts)],items,strict=True):
            assert r["id"]==o["id"] and o["state_tokens"]==r["state_tokens"]
            scored[r["id"]]=o
    assert len(scored)==len(req)
    timer=defaultdict(float)
    changes=[]
    residuals=defaultdict(dict)
    for x in ref:
        o=scored[x["id"]]
        assert o["tokens"]==x["tokens_per_view"]
        a,b=map(odds,o["logits"])
        r=math.tanh((a-b)/2)
        changes.append(abs(r-x["r"]))
        timer[x["qid"]]+=o["seconds"]
        residuals[x["qid"]][x["step"]]={**x,"r":r}
    labels,views,_=load_archive()
    rows=list(score(labels,views,residuals))
    with (RUN/"cases.csv").open(encoding="utf-8-sig") as stream:
        main={(r["arm"],r["qid"]):r["ours"] for r in csv.DictReader(stream)}
    times=[timer[y["qid"]] for y in labels]
    result=dict(n=len(ref),sum_seconds=sum(times),mean_per_trace=mean(times),median_per_trace=median(times),
                median_abs_r_change=median(changes),max_abs_r_change=max(changes),arms={})
    for arm in views[labels[0]["qid"]]:
        sample=[r for r in rows if r["arm"]==arm]
        assert len(sample)==len(labels)
        result["arms"][arm]=dict(
            changes=[r["qid"] for r in sample if r["ours"]!=main[arm,r["qid"]]],
            correct=sum(r["ours"]==r["gold"] for r in sample),
            mean_native=mean(v[arm]["native"]["seconds"] for v in views.values()),
            mean_tree=mean(v[arm]["tree"]["seconds"] for v in views.values()))
    (PAIR/"comparison.json").write_bytes((json.dumps(result,indent=2)+"\n").encode())
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["prepare","compare"])
    if parser.parse_args().action=="prepare":
        prepare()
    else:
        compare()
