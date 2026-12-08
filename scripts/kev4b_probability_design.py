"""Gold-blind complete-menu and binary-ring probability experiments."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

import kev4b_signal_design as first
import kev4b_three_design as three
from kev4b_signal_design import dump, frozen, read, rowkey, signature
from kev4b_three_design import probe, sha


ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results/kev4b_probability_20261202"
SEED="native-kev-probability-ring-v1"


def design(r):
    ids=[c["id"] for c in r["candidates"]]
    assert ids==list("ABCDE")
    cyclic=[ids[t:]+ids[:t] for t in range(5)]
    crossed=[]
    for block in (0,2):
        for t,order in enumerate(cyclic):
            keys=[ids[(ids.index(c)+t+block)%5] for c in order]
            crossed.append(probe(order,keys))
    ring=sorted(ids,key=lambda c:signature(SEED,*rowkey(r),c))
    pairs=[]
    for a,b in zip(ring,ring[1:]+ring[:1]):
        pairs.extend([probe([a,b]),probe([b,a])])
    return dict(positions=[probe(o) for o in cyclic],labels=[probe(ids,k) for k in cyclic],
                orthogonal=crossed,permutations=[probe(o) for o in first.main_plan(ids)["full"][:11]],pairs=pairs)


def examples(part):
    if part=="new":
        return read(OUT/"inputs.jsonl"),defaultdict(dict)
    orig=three.rows("old")
    recent=three.rows("new")
    cache=three.cache("old",orig)
    other=three.cache("new",recent)
    assert set(cache).isdisjoint(other)
    cache.update(other)
    olds={rowkey(r):r for r in read(first.OLD/"labels.jsonl")+read(three.OUT/"labels.jsonl")}
    items=orig+recent
    assert len({rowkey(r) for r in items})==len(items)==424
    frozen(OUT/"old_labels.jsonl",dump([olds[rowkey(r)] for r in items]))
    for r in items:
        r["source_split"]="dev" if r["dataset"]=="CommonsenseQA" or not r["qid"].startswith("test:") else "test"
        r["split"]="historic"
    return items,cache


def run(part,action):
    OUT.mkdir(parents=True,exist_ok=True)
    folder=OUT/part
    folder.mkdir(exist_ok=True)
    rows,cache=examples(part)
    if action=="plan" and (folder/"probe_manifest.jsonl").is_file():
        assert dump(rows)==(folder/"inputs.jsonl").read_bytes()
        return
    if action=="bundle":
        p=folder/"responses.jsonl"
        completed=json.loads((folder/"complete.json").read_bytes())
        assert completed["responses_sha256"]==sha(p)
        expected={(rowkey(m),p["probe_id"]):(p["order"],p["display"]) for m in read(folder/"probe_manifest.jsonl") for p in m["probes"]}
        hashes={rowkey(r):hashlib.sha256(r["evidence"].encode()).hexdigest() for r in rows}
        measured=read(p)
        assert len(expected)==len(measured)==completed["menus"]
        for m in measured:
            k,pid=rowkey(m),m["probe_id"]
            assert expected.pop((k,pid))==(m["order"],m["display"]) and m["returned_keys"]==m["display"]
            assert pid==probe(m["order"],m["display"])["probe_id"] and pid not in cache[k]
            assert m["evidence_sha256"]==hashes[k] and m["run_id"]==completed["run_id"]
            assert m["forwards"]==2 and len(m["logits"])==len(m["order"]) and all(map(math.isfinite,m["logits"]))
            cache[k][pid]=m
    out=[]
    for r in rows:
        k=rowkey(r)
        groups=design(r)
        if action=="plan":
            distinct={p["probe_id"]:p for g in groups.values() for p in g}
            out.append(dict(dataset=k[0],qid=k[1],probes=[p for pid,p in distinct.items() if pid not in cache[k]]))
            continue
        def view(probe_info):
            m=cache[k][probe_info["probe_id"]]
            assert probe_info["order"]==m["order"] and probe_info["display"]==m["display"]
            return {key:m[key] for key in ("order","display","logits","tokens","processed_tokens","forwards","seconds")}
        vs={g:[view(p) for p in seq] for g,seq in groups.items()}
        out.append(dict(dataset=k[0],qid=k[1],group=r["group"],split=r["split"],source_split=r["source_split"],
                        pool=[c["id"] for c in r["candidates"]],original=vs["positions"][0],**vs))
    if action=="plan":
        frozen(folder/"inputs.jsonl",dump(rows))
        frozen(folder/"probe_manifest.jsonl",dump(out))
        print(part,len(rows),"questions,",sum(len(r["probes"]) for r in out),"new physical menus")
    else:
        frozen(OUT/f"{part}_bundles.jsonl",dump(out))
        print(part,len(out),"complete scored bundles")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=("plan","bundle"))
    ap.add_argument("part",choices=("old","new"))
    a=ap.parse_args()
    run(a.part,a.action)
