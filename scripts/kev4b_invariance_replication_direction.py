"""Within-original-rank association of neutral probability movements with truth."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax

from kev4b_invariance_replication_score import STUDY, OPTIONS, GROUPS, save, sha, clustered_indices
from kev4b_signal_design import dump, frozen, read, rowkey

OUT=STUDY/"direction"


def predict(part):
    path=STUDY/f"{part}_bundles.jsonl"
    rows=[]
    for q in read(path):
        vs=q["views"]
        orig=softmax(vs["original"]["logits"])
        top,runner=np.argsort(-orig,kind="stable")[:2]
        ps=np.stack([softmax(vs[k]["logits"]) for k in GROUPS["neutral5"]])
        rows.append({**{k:q[k] for k in ("dataset","qid","group","source_split","split")},
                     "top":int(top),"runner":int(runner),"p_top":float(orig[top]),"p_runner":float(orig[runner]),
                     "runner_change":float(ps[:,runner].mean()-orig[runner]),
                     "top_loses":bool(np.any(ps.argmax(axis=1)!=top))})
    dest=OUT/f"{part}_blind.jsonl"
    frozen(dest,dump(rows))
    save(OUT/f"{part}_blind_manifest.json",{"predictions":sha(dest),"source":sha(path)})


def score(part):
    path=OUT/f"{part}_blind.jsonl"
    assert sha(path)==json.loads((OUT/f"{part}_blind_manifest.json").read_bytes())["predictions"]
    qs=read(path);keys={rowkey(q):OPTIONS.index(q["gold"][0]) for q in read(STUDY/f"{part}_labels.jsonl")}
    y=np.array([keys[rowkey(q)] for q in qs])
    ix=clustered_indices(qs,part=="matched")
    runner_hit=np.array([q["runner"] for q in qs])==y
    top_wrong=np.array([q["top"] for q in qs])!=y
    def contrast(hit,p0,eligible,a,b):
        masks=[eligible&a,eligible&b]
        result={"cells":[{"events":int(sum(hit&f)),"n":int(sum(f)),
                          "mean_original_p":float(p0[f].mean()) if f.any() else None} for f in masks]}
        if all(f.any() for f in masks):
            den=[f[ix].sum(axis=1) for f in masks]
            valid=(den[0]>0)&(den[1]>0)
            rates=[(hit&f)[ix].sum(axis=1)[valid]/d[valid] for f,d in zip(masks,den)]
            result["difference"]=[float(hit[masks[0]].mean()-hit[masks[1]].mean()),
                                  *np.quantile(rates[0]-rates[1],[.025,.975]).tolist()]
        return result
    pb=np.array([q["p_runner"] for q in qs])
    delta=np.array([q["runner_change"] for q in qs]);pt=np.array([q["p_top"] for q in qs]);loss=np.array([q["top_loses"] for q in qs])
    res={}
    for lo,hi in ((0,1),(.2,.4)):
        res[f"runner_p_{lo}_{hi}_rise_minus_fall"]=contrast(runner_hit,pb,(pb>=lo)&(pb<hi),delta>0,delta<0)
    res["top_p90_error_loses_minus_stays"]=contrast(top_wrong,pt,pt>=.9,loss,~loss)
    res["all_top_error_loses_minus_stays"]=contrast(top_wrong,pt,np.ones(len(qs),bool),loss,~loss)
    save(OUT/f"{part}_summary.json",res)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","predict","score"));p.add_argument("--part",choices=("natural","matched"))
    args=p.parse_args();OUT.mkdir(exist_ok=True,parents=True)
    if args.action=="freeze":
        save(OUT/"plan.json",{"script":sha(Path(__file__)),"focus":"Original rank two, mean probability up vs down at fixed rank and original p within [0.2,0.4); original p>=0.9 and top loses at least once vs stays. Counts, original probability and clustered conditional rate differences."})
    else:
        assert sha(Path(__file__))==json.loads((OUT/"plan.json").read_bytes())["script"]
        {"predict":predict,"score":score}[args.action](args.part)
