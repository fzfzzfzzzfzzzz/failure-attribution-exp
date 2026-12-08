"""Quantify what can actually be recovered when the KEV winner changes."""
import argparse
import json
from pathlib import Path

import numpy as np

from kev4b_invariance_mechanism import BASE, FAMILIES, IDS, ci, gold, save, sha
from kev4b_signal_design import dump, frozen, read, rowkey

OUT=BASE/"transitions"


def outcomes(q):
    z={k:np.asarray(v["logits"]) for k,v in q["views"].items()}
    a=int(np.argmax(z["original"]))
    neutral=FAMILIES["word"]+FAMILIES["format"]
    tested={}
    for c in range(5):
        if c==a:
            continue
        # Both contestants remain in every menu and neither is named by the six rival-only prompts.
        rivals=[k for k in FAMILIES["focus"] if k[-1] not in (IDS[c],IDS[a])]
        assert len(rivals)==6
        d=np.asarray([z[v][c]-z[v][a] for v in rivals])
        e=np.asarray([z[v][c]-z[v][a] for v in neutral])
        if (d>0).sum()>=4 and (e>0).sum()>=3:
            tested[c]=float(min(d.mean(),e.mean()))
    eligible=[c for c in tested if tested[c]>0]
    final=max(eligible,key=lambda c:(tested[c],-c)) if eligible else a
    return {**{k:q[k] for k in ("dataset","qid","split","source_split")}, "original":a, "agreement_choice":final,
            "winners":{fam:[int(np.argmax(z[k])) for k in views] for fam,views in FAMILIES.items()}}


def predict():
    rows=[outcomes(q) for q in read(BASE/"new_bundles.jsonl")]
    frozen(OUT/"blind.jsonl",dump(rows))
    save(OUT/"blind_manifest.json",{"predictions":sha(OUT/"blind.jsonl"),"n":len(rows)})


def score(qs,keys):
    y=np.array([keys[rowkey(q)] for q in qs])
    orig=np.array([q["original"] for q in qs]);new=np.array([q["agreement_choice"] for q in qs])
    correct=orig==y;rescues=(~correct)&(new==y);harms=correct&(new!=y)
    strata=np.array([q["source_split"] if q["dataset"]=="ExactMath5" else q["split"] for q in qs])
    rng=np.random.default_rng(2120371)
    ix=np.hstack([rng.choice(np.flatnonzero(strata==s),size=(10000,sum(strata==s))) for s in sorted(set(strata))])
    result={"n":len(qs),"original_correct":int(sum(correct)), "agreement_choice_correct":int(sum(new==y)),
            "switches":int(sum(new!=orig)),"rescues":int(rescues.sum()),"harms":int(harms.sum()),
            "accuracy_delta":ci(rescues.astype(float)-harms.astype(float),ix),"families":{}}
    for fam in list(FAMILIES)+["all"]:
        winners=np.asarray([sum(q["winners"].values(),[]) if fam=="all" else q["winners"][fam] for q in qs])
        different=(winners!=orig[:,None]).any(axis=1)
        contains_gold=(winners==y[:,None]).any(axis=1)
        result["families"][fam]={"changed":int(different.sum()),"original_errors":int(sum(~correct)),
            "gold_appears_on_previously_wrong":int(sum((~correct)&contains_gold)),
            "changes_without_gold_on_previously_wrong":int(sum((~correct)&different&~contains_gold)),
            "originally_correct_knocked_out_at_least_once":int(sum(correct&different))}
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("stage",choices=("freeze","predict","evaluate"))
    cmd=parser.parse_args().stage;OUT.mkdir(exist_ok=True,parents=True)
    if cmd=="freeze":
        save(OUT/"plan.json",{"script":sha(Path(__file__)),"purpose":"Report label-free winner sets and distinguish true alternative availability from changed-but-wrong. Secondary transparent gate: require competitor to beat original in >=4/6 third-party focal prompts and >=3/5 neutral views, and positive mean margin in each. Among qualifying candidates select the highest minimum of both margins. No fitting."})
    else:
        assert sha(Path(__file__))==json.loads((OUT/"plan.json").read_bytes())["script"]
        if cmd=="predict":
            predict()
        else:
            assert sha(OUT/"blind.jsonl")==json.loads((OUT/"blind_manifest.json").read_bytes())["predictions"]
            qs=read(OUT/"blind.jsonl");keys=gold(BASE/"new_labels.jsonl")
            save(OUT/"summary.json",{ds:score([q for q in qs if q["dataset"]==ds],keys) for ds in sorted({q["dataset"] for q in qs})})
