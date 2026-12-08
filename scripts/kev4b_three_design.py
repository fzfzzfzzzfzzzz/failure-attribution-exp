"""Freeze blind factorial probes and assemble semantic-ID-aligned native KEV observations."""
import argparse
from collections import defaultdict
import hashlib
import itertools
import json
import math
from pathlib import Path

import kev4b_signal_design as prior
from kev4b_signal_design import dump, frozen, read, rowkey, signature


ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results/kev4b_three_20261201"
SEED="native_kev_three_factorials_v1"


def rows(part):
    return prior.rows_for("old") if part=="old" else read(OUT/"inputs.jsonl")


def probe(order, display=None):
    ids=list(order)
    keys=ids.copy() if display is None else list(display)
    assert len(ids)==len(keys)==len(set(ids))==len(set(keys))
    return dict(probe_id=signature(SEED,ids,keys),order=ids,display=keys)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cache(part, items):
    out=defaultdict(dict)
    expected={rowkey(r):hashlib.sha256(r["evidence"].encode()).hexdigest() for r in items}
    if part=="old":
        for k,lookup in prior.load_scores("old",items).items():
            for order,m in lookup.items():
                p=probe(order)
                out[k][p["probe_id"]]=dict(m,**{"display":p["display"]})
    for stage in (["old_main"] if part=="old" else ["new_base","new_main"]):
        folder=OUT/stage
        p=folder/"responses.jsonl"
        if not p.exists():
            continue
        completed=json.loads((folder/"complete.json").read_text(encoding="utf-8-sig"))
        assert sha(p)==completed["responses_sha256"]
        declared={(rowkey(r),v["probe_id"]):(v["order"],v["display"]) for r in read(folder/"probe_manifest.jsonl") for v in r["probes"]}
        measured=read(p)
        assert len(declared)==len(measured)==completed["menus"]
        for m in measured:
            k=rowkey(m)
            pid=m["probe_id"]
            assert declared.pop((k,pid))==(m["order"],m["display"])
            assert probe(m["order"],m["display"])["probe_id"]==pid and m["evidence_sha256"]==expected[k]
            assert len(m["logits"])==len(m["order"]) and all(map(math.isfinite,m["logits"]))
            assert m["forwards"]==2 and pid not in out[k]
            out[k][pid]=m
    return out


def design(r, original):
    ids=[c["id"] for c in r["candidates"]]
    assert original["order"]==ids==original["display"] and set(ids)==set("ABCDE")
    ranked=sorted(ids,key=lambda c:(-original["logits"][ids.index(c)],c))
    a,b=ranked[:2]
    j,c,d=sorted(ranked[2:],key=lambda i:signature(SEED,*rowkey(r),i))
    groups={
        "deletion":[probe(v) for v in ([j,a,b,c,d],[a,b,c,d,j],[a,b,c,d],[j,b,a,c,d],[b,a,c,d,j],[b,a,c,d])],
        "bystander":[probe(v) for v in ([a,b,c,d,j],[a,b,d,c,j],[b,a,c,d,j],[b,a,d,c,j])],
        "labels":[probe(ids,ids[t:]+ids[:t]) for t in range(5)],
        "permutations":[probe(v) for v in prior.main_plan(ids)["full"][:13]]
    }
    orig=probe(ids)
    def count(seq):
        return len({v["probe_id"] for v in [orig,*seq]})
    arms=("deletion","bystander","labels")
    budgets={g:count(groups[g]) for g in arms}
    budgets["joint"]=count(itertools.chain.from_iterable(groups[g] for g in arms))
    assert max(budgets.values())<=len(groups["permutations"])==13
    return dict(a=a,b=b,j=j,c=c,d=d,budgets=budgets),groups


def run(part, action, phase):
    items=rows(part)
    assert len(items)==(232 if part=="old" else 192) and len({rowkey(r) for r in items})==len(items)
    folder=OUT/f"{part}_{phase}"
    if action=="plan":
        folder.mkdir(parents=True,exist_ok=True)
        if (folder/"probe_manifest.jsonl").is_file():
            assert dump(items)==(folder/"inputs.jsonl").read_bytes()
            print("Using frozen requests",folder)
            return
    lookup=cache(part,items)
    manifests,designs,bundles=[],[],[]
    for r in items:
        k=rowkey(r)
        ids=[c["id"] for c in r["candidates"]]
        origin=probe(ids)
        have=lookup[k]
        if phase=="base":
            assert part=="new" and action=="plan"
            meta,groups={},{"original":[origin]}
        else:
            meta,groups=design(r,have[origin["probe_id"]])
        unique={p["probe_id"]:p for group in groups.values() for p in group}
        if action=="plan":
            manifests.append(dict(dataset=k[0],qid=k[1],probes=[p for pid,p in unique.items() if pid not in have]))
            designs.append(dict(dataset=k[0],qid=k[1],**meta,groups={g:[p["probe_id"] for p in probes] for g,probes in groups.items()}))
        else:
            def measured(p):
                m=have[p["probe_id"]]
                assert p["order"]==m["order"] and p["display"]==m["display"]
                return {f:m[f] for f in ("order","display","logits","tokens","processed_tokens","forwards","seconds")}
            bundles.append(dict(dataset=k[0],qid=k[1],group=r["group"],split=r["split"],pool=ids,**meta,
                                original=measured(origin),**{g:[measured(p) for p in probes] for g,probes in groups.items()}))
    if action=="plan":
        frozen(folder/"inputs.jsonl",dump(items))
        frozen(folder/"designs.jsonl",dump(designs))
        frozen(folder/"probe_manifest.jsonl",dump(manifests))
        print(part,phase,len(items),sum(len(m["probes"]) for m in manifests),"requested menus")
    else:
        frozen(OUT/f"{part}_bundles.jsonl",dump(bundles))
        print(part,len(bundles),"complete bundles")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=("plan","bundle"))
    ap.add_argument("part",choices=("old","new"))
    ap.add_argument("--phase",choices=("main","base"),default="main")
    a=ap.parse_args()
    run(a.part,a.action,a.phase)
