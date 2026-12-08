"""Construct new matched option blocks; each problem in a block has a different correct answer."""
from collections import Counter, defaultdict
import hashlib
import json
import random
import re

from kev4b_invariance_exact import ROOT, OUT as PREVIOUS, FAMILIES, IDS, INSTRUCTION, parameters, render, target, correct
from kev4b_signal_design import dump, frozen, read


OUT=ROOT/"results/kev4b_invariance_replication_20261202"
SEED="matched-answer-bank-fresh-exact-replication-v1"


def build_family(name, seen_stems):
    rng=random.Random(f"{SEED}/{name}")
    pool=defaultdict(list)
    while sum(len(x) for x in pool.values())<250:
        fields=parameters(name,rng)
        val=target(name,fields)
        if val.denominator!=1 or val<=12:
            continue
        stem,annotations=render(name,fields)
        if stem in seen_stems or str(int(val)) in re.findall(r"\d+",stem+" ".join(annotations.values())):
            continue
        seen_stems.add(stem)
        pool[int(val)].append((fields,stem,annotations))
    uses=set()
    for block in range(12):
        for _ in range(5000):
            available=sorted(k for k,vs in pool.items() if vs)
            start=rng.randrange(len(available)-4)
            local=[v for v in available[start:start+12] if v<=available[start]*1.6]
            if len(local)<5:
                continue
            vals=tuple(sorted(rng.sample(local,5)))
            if vals not in uses:
                break
        else:
            raise ValueError(f"Could not build five distinct matched values for {name}/{block}")
        uses.add(vals)
        menu=list(vals);rng.shuffle(menu)
        cases=[]
        for value in sorted(vals):
            fields,stem,annotations=pool[value].pop()
            gold_indices=[i for i,x in enumerate(menu) if correct(name,fields,x)]
            assert len(gold_indices)==1 and value==menu[gold_indices[0]]
            cases.append((fields,stem,annotations,gold_indices[0]))
        rng.shuffle(cases)
        yield block,menu,cases


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    previous={q["evidence"] for q in read(PREVIOUS/"exact_inputs.jsonl")}
    seed_stems=set(previous)
    inputs,labels,extras,facts=[],[],[],[]
    by_block=defaultdict(list)
    for name in FAMILIES:
        for block,menu,cases in build_family(name,seed_stems):
            group=f"matched-{name}-{block:02d}"
            wave="confirm" if block<6 else "reserve"
            opts=[dict(id=c,text=str(v)) for c,v in zip(IDS,menu)]
            for j,(fields,stem,annotations,answer) in enumerate(cases):
                qid=f"{group}-{j}"
                head={"dataset":"ExactMath5","qid":qid}
                inputs.append(dict(**head,group=group,split=wave,source_split=name,evidence=stem,instruction=INSTRUCTION,
                                   question_id="answer",candidates=opts))
                labels.append(dict(**head,gold=[IDS[answer]]))
                extras.append(dict(**head,**annotations))
                facts.append(dict(**head,group=group,family=name,wave=wave,operands=fields))
                by_block[group].append((tuple(menu),answer))
    assert {r["evidence"] for r in inputs}.isdisjoint(previous)
    assert len(inputs)==480 and len(by_block)==96
    assert all(len({m for m,_ in v})==1 and sorted(y for _,y in v)==list(range(5)) for v in by_block.values())
    for name,rows in (("inputs",inputs),("labels",labels),("annotations",extras),("facts",facts)):
        frozen(OUT/f"matched_{name}.jsonl",dump(rows))
    manifest={"seed":SEED,"questions":480,"matched_blocks":96,"families":FAMILIES,"prior_stem_overlaps":0,
              "n_per_wave":dict(Counter(q["split"] for q in inputs)),
              "assertion":"A predictor using only menu and order is constant within a five-question block and can get exactly one of the five correct.",
              "sha256":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [*OUT.glob("matched_*.jsonl")]}}
    frozen(OUT/"matched_manifest.json",(json.dumps(manifest,indent=2)+"\n").encode())
    print("Ready:",len(inputs),"questions,",len(by_block),"matched blocks")


if __name__=="__main__":
    main()
