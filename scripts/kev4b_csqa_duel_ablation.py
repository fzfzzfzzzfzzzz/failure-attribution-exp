"""Separate counting, winning margin size and order-sensitive edges on identical CommonsenseQA matchups."""
import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from kev4b_csqa_duel_score import IDS, N_BOOT, OUT as PRIMARY, PARTS, STUDY, paired, save
from kev4b_signal_design import dump, frozen, read
from kev4b_three_design import sha


OUT = STUDY / "ablation"
PATH = ("wins","net_strict","strict_margin","margin")


def freeze():
    OUT.mkdir(exist_ok=True,parents=True)
    save(OUT / "plan.json", {"code":sha(Path(__file__)), "path":PATH,
        "comparison":"Secondary descriptive fixed-cost ablations. Replace raw double-order wins by wins minus strict losses, then weight the same order-stable edges by the average aligned logit margin, then retain order-sensitive edges too. Also test using the margin to break tied highest strict win counts, and retaining the original unless strict wins and full margin agree. Each rule fixed before evaluating the new data. Report within-source question-paired contrasts and 95% intervals; these exploratory intervals are unadjusted."})


def score_one(q):
    index = dict(zip(IDS,range(5)))
    lookup = {}
    for r in q["pairs_a"]+q["pairs_b"]:
        x,y = (index[c] for c in r["order"])
        assert (x,y) not in lookup and r["order"]==r["display"]
        lookup[x,y] = r["logits"][0]-r["logits"][1]
    assert len(lookup)==20
    counts = np.zeros(5,dtype=int)
    net = np.zeros(5,dtype=int)
    hard = np.zeros(5)
    full = np.zeros(5)
    for i,j in combinations(range(5),2):
        a,b = lookup[i,j],-lookup[j,i]
        value=(a+b)/2
        full[i]+=value
        full[j]-=value
        sign=int(a>0 and b>0)-int(a<0 and b<0)
        if sign:
            counts[i if sign>0 else j]+=1
            net[i]+=sign
            net[j]-=sign
            hard[i]+=value
            hard[j]-=value
    z = q["original"]["logits"]
    def choose(score,tiebreak):
        top=np.flatnonzero(np.max(score)-score<=1e-12)
        return max(top,key=lambda i:(tiebreak[i],-i))
    o=int(np.argmax(z)); w=choose(counts,z)
    m=choose(full/5,np.zeros(5))  # The direct full-graph rule breaks a numerical tie by letter.
    candidates = np.flatnonzero(counts==max(counts))
    tie_winner=max(candidates,key=lambda i:(full[i],z[i],-i))
    picked = dict(original=o,wins=w,net_strict=choose(net,z),strict_margin=choose(hard/5,z),margin=m,
                  wins_margin_tie=tie_winner,consensus=w if w==m else o)
    return {**{k:q[k] for k in ("qid","split","source_split")},"choices":{k:IDS[v] for k,v in picked.items()}}


def predict(part):
    bundle=STUDY/f"{part}_bundles.jsonl"
    rows=[score_one(q) for q in read(bundle)]
    prior=read(PRIMARY/f"{part}_blind.jsonl")
    for r,q in zip(rows,prior,strict=True):
        assert r["qid"]==q["qid"] and all(r["choices"][k]==q["choices"][k] for k in ("original","wins","margin"))
    dest=OUT/f"{part}_blind.jsonl"
    frozen(dest,dump(rows))
    save(OUT/f"{part}_manifest.json",{"source":sha(bundle),"predictions":sha(dest),"plan":sha(OUT/"plan.json")})


def score():
    for part in PARTS:
        assert sha(OUT/f"{part}_blind.jsonl")==json.loads((OUT/f"{part}_manifest.json").read_bytes())["predictions"]
    results={}
    for source_index,part in enumerate(PARTS):
        rows=read(OUT/f"{part}_blind.jsonl")
        gold={q["qid"]:q["gold"][0] for q in read(STUDY/f"{part}_labels.jsonl")}
        y=np.array([gold[q["qid"]] for q in rows])
        choices={k:np.array([q["choices"][k] for q in rows]) for k in rows[0]["choices"]}
        contrasts=[*zip(PATH[1:],PATH[:-1]),("wins_margin_tie","wins"),("consensus","original")]
        stats={}
        changes=np.stack([(choices[a]==y).astype(int)-(choices[b]==y).astype(int) for a,b in contrasts],axis=1)
        rng=np.random.default_rng(261202+source_index)
        draws=np.zeros((N_BOOT,len(contrasts)))
        waves=np.array([q["split"] for q in rows])
        for wave in np.unique(waves):
            ix=np.flatnonzero(waves==wave)
            weights=rng.multinomial(len(ix),np.full(len(ix),1/len(ix)),size=N_BOOT)
            draws+=weights @ changes[ix]
        cis=np.quantile(draws/len(y),[.025,.975],axis=0).T
        for i,(a,b) in enumerate(contrasts):
            stats[f"{a} vs {b}"]={**paired(y,choices[a],choices[b],np.arange(len(y))),"ci95":cis[i].tolist()}
        results[part]={"correct":{k:int(sum(v==y)) for k,v in choices.items()},"contrasts":stats}
    save(OUT/"summary.json",results)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","predict","score"))
    p.add_argument("--part",choices=PARTS)
    args=p.parse_args()
    freeze()
    if args.action=="predict":
        if not args.part: p.error("predict requires --part")
        predict(args.part)
    if args.action=="score":
        score()
