"""Build blind menu plans, reuse exact native-KEV requests, and align returned scores."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random

from choice_response_collect import probes


ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT/"results/choice_response_20261201"
OUT = ROOT/"results/kev4b_signal_search_20261201"
DATASETS = {"CommonsenseQA", "AQuA-RAT"}
SEED = "native-crossed-menus-challenger-v1"


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return [json.loads(s) for s in f if s.strip()]


def dump(rows):
    return "".join(json.dumps(r,ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n" for r in rows).encode()


def frozen(path, data):
    if path.exists():
        if path.read_bytes()!=data:
            raise ValueError(f"Different freeze already present at {path}")
    else:
        path.write_bytes(data)


def signature(*x):
    return hashlib.sha256(json.dumps(x,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()


def rowkey(r):
    return r["dataset"],r["qid"]


def rows_for(part):
    rows=read((OLD if part=="old" else OUT)/"inputs.jsonl")
    fields=("dataset","qid","group","split","evidence","instruction","question_id","candidates")
    result=[{k:r[k] for k in fields} for r in rows if r["dataset"] in DATASETS]
    assert len({rowkey(r) for r in result})==len(result)
    assert all(len(r["candidates"])==5 for r in result)
    return result


def main_plan(ids):
    scout=probes(ids)
    assert scout["base_full"]==6 and len(scout["full"])==11 and len(scout["deleted"])==5
    rng=random.Random(signature(SEED,"budget",ids))
    full=scout["full"].copy()
    while len(full)<15:
        order=list(ids)
        rng.shuffle(order)
        if order not in full:
            full.append(order)
    # Each removed identity is tested under exactly the original and reversed order.
    cross=[dict(order=[c for c in full[parent] if c!=omit],parent=parent,omit=omit)
           for omit in ids for parent in (0,1)]
    return dict(base_full=scout["base_full"],full=full,deleted=scout["deleted"],cross=cross)


def softmax(probe):
    z=probe["logits"]
    h=max(z)
    w=[math.exp(v-h) for v in z]
    return {c:v/sum(w) for c,v in zip(probe["order"],w,strict=True)}


def winner(probe):
    return min(probe["order"],key=lambda c:(-probe["logits"][probe["order"].index(c)],c))


def challenge_plan(r, plan, scored):
    ids=plan["full"][0]
    full=[scored[tuple(o)] for o in plan["full"][:plan["base_full"]]]
    dels=[scored[tuple(p["order"])] for p in plan["deleted"]]
    a=winner(full[0])
    competitors=[c for c in ids if c!=a]
    def rank(c):
        views=[p for p in full+dels if a in p["order"] and c in p["order"]]
        return (sum(winner(p)==c for p in views)/len(views),
                sum(softmax(p)[c] for p in views)/len(views),softmax(full[0])[c])
    x=min(competitors,key=lambda c:(*[-v for v in rank(c)],c))
    others=sorted((i for i in ids if i not in (x,a)),key=lambda c:signature(SEED,*rowkey(r),c))
    return dict(a=a,x=x,companions=others[:2],orders=[o for j in others[:2] for o in ([a,x,j],[x,a,j])])


def load_scores(part, rows):
    data=defaultdict(dict)
    expected={rowkey(r):hashlib.sha256(r["evidence"].encode()).hexdigest() for r in rows}
    def add(key,m):
        order=tuple(m["order"])
        assert len(order)==len(m["logits"]) and all(map(math.isfinite,m["logits"]))
        if order in data[key]:
            if data[key][order]["logits"]!=m["logits"]:
                raise ValueError(f"Native logits differ for exact cached request {key}/{order}")
        else:
            data[key][order]=m
    if part=="old":
        for b in read(OLD/"responses.jsonl"):
            k=rowkey(b)
            if b["model"]!="native" or k not in expected:
                continue
            assert b["evidence_sha256"]==expected[k]
            for m in b["full"]+b["deleted"]:
                add(k,m)
    for wave in (1,2):
        p=OUT/f"{part}_wave{wave}"/"responses.jsonl"
        if p.is_file():
            for m in read(p):
                k=rowkey(m)
                assert k in expected and m["evidence_sha256"]==expected[k]
                assert m["probe_id"]==signature(m["order"])
                add(k,m)
    return data


def plan_wave(part,wave):
    folder=OUT/f"{part}_wave{wave}"
    folder.mkdir(parents=True,exist_ok=True)
    rows=rows_for(part)
    if (folder/"probe_manifest.jsonl").exists():
        assert dump(rows)==(folder/"inputs.jsonl").read_bytes()
        print("Using existing freeze",folder)
        return
    cache=load_scores(part,rows)
    manifests,designs=[],[]
    for r in rows:
        k=rowkey(r)
        ids=[c["id"] for c in r["candidates"]]
        plan=main_plan(ids)
        if wave==1:
            orders=plan["full"]+[d["order"] for d in plan["deleted"]+plan["cross"]]
        else:
            plan=challenge_plan(r,plan,cache[k])
            orders=plan["orders"]
        need=[dict(probe_id=signature(list(o)),order=list(o)) for o in dict.fromkeys(map(tuple,orders)) if o not in cache[k]]
        manifests.append(dict(dataset=k[0],qid=k[1],probes=need))
        designs.append(dict(dataset=k[0],qid=k[1],design=plan,unique_menus=len(set(map(tuple,orders))),additional=len(need)))
    frozen(folder/"inputs.jsonl",dump(rows))
    frozen(folder/"designs.jsonl",dump(designs))
    frozen(folder/"probe_manifest.jsonl",dump(manifests))
    print(part,wave,len(rows),sum(r["additional"] for r in designs),"new menu evaluations",flush=True)


def bundle(part):
    rows=rows_for(part)
    cache=load_scores(part,rows)
    out=[]
    for r in rows:
        k=rowkey(r)
        lookup=cache[k]
        ids=[c["id"] for c in r["candidates"]]
        p=main_plan(ids)
        ch=challenge_plan(r,p,lookup)
        def view(order):
            m=lookup[tuple(order)]
            return {f:m[f] for f in ("order","logits","tokens","processed_tokens","forwards","seconds")}
        d=[dict(**view(s["order"]),parent=s["parent"]) for s in p["deleted"]]
        cross=[dict(**view(s["order"]),parent=s["parent"],omit=s["omit"]) for s in p["cross"]]
        out.append(dict(dataset=k[0],qid=k[1],group=r["group"],split=r["split"],model="native",condition="full",
                        pool=ids,base_full=p["base_full"],full=[view(o) for o in p["full"]],deleted=d,cross=cross,
                        challenge=dict(a=ch["a"],x=ch["x"],companions=ch["companions"],views=[view(o) for o in ch["orders"]])))
    frozen(OUT/f"{part}_bundles.jsonl",dump(out))
    print("Verified complete aligned scores",part,len(out))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=("plan","bundle"))
    ap.add_argument("part",choices=("old","new"))
    ap.add_argument("--wave",type=int,choices=(1,2),default=1)
    a=ap.parse_args()
    plan_wave(a.part,a.wave) if a.action=="plan" else bundle(a.part)
