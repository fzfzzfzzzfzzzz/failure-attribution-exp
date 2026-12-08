"""Prospective replication of fixed probability means, independent blocks and output-only selection."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp, softmax
from scipy.stats import binomtest

from kev4b_signal_design import dump, frozen, read, rowkey


ROOT=Path(__file__).resolve().parents[1]
STUDY=ROOT/"results/kev4b_invariance_replication_20261202"
OUT=STUDY/"scoring"
OPTIONS="ABCDE"
GROUPS={"original":("original",),"neutral5":("word1","word2","word3","format1","format2"),
        "word3":("word1","word2","word3"),"format2":("format1","format2"),
        "neutral4":("original","word1","word2","word3"),
        "structured4":("original","table","relation","inverse"),"equation_pair":("relation","inverse"),
        "fact_pair":("original","table")}


def sha(path):
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path,value):
    frozen(path,(json.dumps(value,indent=2,allow_nan=False)+"\n").encode())


def make_choice(q):
    assert q["pool"]==list(OPTIONS)
    views=q["views"] | q.get("extra_views",{})
    ps={k:softmax(np.asarray(v["logits"],dtype=float)) for k,v in views.items()}
    assert all(len(p)==5 and np.isfinite(p).all() for p in ps.values())
    probs={a:np.mean([ps[k] for k in members],axis=0).tolist() for a,members in GROUPS.items() if set(members)<=ps.keys()}
    choices={a:OPTIONS[int(np.argmax(p))] for a,p in probs.items()}
    return {**{f:q[f] for f in ("dataset","qid","group","split","source_split")},"probs":probs,"choices":choices}


def predict(part):
    path=STUDY/f"{part}_bundles.jsonl"
    qs=[make_choice(q) for q in read(path)]
    assert len(qs)==len({rowkey(q) for q in qs})=={"natural":1280,"matched":480}[part]
    if part=="matched":
        assert all("structured4" in q["probs"] for q in qs)
    dest=OUT/f"{part}_blind.jsonl"
    frozen(dest,dump(qs))
    save(OUT/f"{part}_blind_manifest.json",{"questions":len(qs),"raw":sha(path),"predictions":sha(dest)})


def clustered_indices(qs,matched):
    strata=defaultdict(lambda: defaultdict(list))
    for i,q in enumerate(qs):
        stratum=(q["source_split"],q["split"]) if matched else q["split"]
        group=q["group"] if matched else q["qid"]
        strata[stratum][group].append(i)
    rng=np.random.default_rng(342761)
    samples=[]
    for s,groups in sorted(strata.items()):
        blocks=np.asarray(list(groups.values()),dtype=int)
        assert len(blocks.shape)==2 and blocks.shape[1]==(5 if matched else 1)
        picks=rng.integers(0,len(blocks),size=(10000,len(blocks)))
        samples.append(blocks[picks].reshape(10000,-1))
    return np.hstack(samples)


def estimate(x,ix):
    vals=np.asarray(x)
    boot=vals[ix].mean(axis=1)
    return {"mean":float(vals.mean()),"ci95":np.quantile(boot,[.025,.975]).tolist(),
            "ci97_5":np.quantile(boot,[.0125,.9875]).tolist()}


def summarize(qs,keys,matched,with_ci):
    n=len(qs); y=np.array([keys[rowkey(q)] for q in qs])
    ix=clustered_indices(qs,matched) if with_ci else None
    result={"n":n,"arms":{},"paired":{}}
    vals={}
    for a in qs[0]["probs"]:
        p=np.array([q["probs"][a] for q in qs])
        hit=(p.argmax(axis=1)==y).astype(int)
        loss=-np.log(np.maximum(p[np.arange(n),y],1e-15))
        brier=((p-np.eye(5)[y])**2).sum(axis=1)
        result["arms"][a]={"correct":int(hit.sum()),"nll":float(loss.mean()),"brier":float(brier.mean())}
        vals[a]={"accuracy":hit,"nll":loss,"brier":brier}
    comparisons=[("neutral5","original"),("word3","original"),("format2","original")]
    if matched:
        comparisons.extend([("structured4","original"),("structured4","neutral4"),("equation_pair","fact_pair")])
    for a,b in comparisons:
        d=vals[a]["accuracy"]-vals[b]["accuracy"]
        changed=sum(q["choices"][a]!=q["choices"][b] for q in qs)
        r,h=int(sum(d==1)),int(sum(d==-1))
        out={"changed":changed,"rescues":r,"harms":h,
             "neither_correct_on_switch":int(changed-r-h)}
        for m in vals[a]:
            diff=vals[a][m]-vals[b][m]
            out[m]=estimate(diff,ix) if ix is not None else {"mean":float(diff.mean())}
        if not matched and r+h:
            out["exact_two_sided_paired_p"]=float(binomtest(r,r+h,.5).pvalue)
        result["paired"][f"{a} minus {b}"]=out
    return result


def score(part):
    blind=OUT/f"{part}_blind.jsonl"
    assert json.loads((OUT/f"{part}_blind_manifest.json").read_bytes())["predictions"]==sha(blind)
    qs=read(blind); flags={rowkey(q):OPTIONS.index(q["gold"][0]) for q in read(STUDY/f"{part}_labels.jsonl")}
    matched=part=="matched"
    assert set(flags)=={rowkey(q) for q in qs}
    result={"full":summarize(qs,flags,matched,True),"waves":{}}
    for wave in ("confirm","reserve"):
        result["waves"][wave]=summarize([q for q in qs if q["split"]==wave],flags,matched,True)
    if matched:
        result["families"]={f:summarize([q for q in qs if q["source_split"]==f],flags,True,False)
                            for f in sorted({q["source_split"] for q in qs})}
        result["all_blocks_answer_only_correct"]=len({q["group"] for q in qs})
    save(OUT/f"{part}_summary.json",result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","predict","score","select"))
    p.add_argument("--part",choices=("natural","matched"));p.add_argument("--input",type=Path)
    args=p.parse_args();OUT.mkdir(exist_ok=True,parents=True)
    if args.action=="freeze":
        save(OUT/"plan.json",{"script":sha(Path(__file__)),"config":sha(ROOT/"configs/kev4b_invariance_replication_20261202.json"),
                             "arms":GROUPS,"primary":"neutral5 vs original on each population; cluster complete matched blocks."})
    elif args.action=="select":
        if args.input is None: p.error("--input is required")
        for row in read(args.input):
            record=make_choice(row)
            # Input-only mode also works away from the study workspace, with no answers available.
            print(json.dumps({k:record[k] for k in ("qid","choices","probs")}))
    else:
        assert sha(Path(__file__))==json.loads((OUT/"plan.json").read_bytes())["script"]
        if args.part is None:p.error("--part is required")
        {"predict":predict,"score":score}[args.action](args.part)
