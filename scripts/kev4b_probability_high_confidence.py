"""Fixed cut at 90% original confidence crossed with orthogonal-menu winner instability."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from kev4b_probability_calibration import DIR,OUT,TASKS,ci,frozen,jsbytes,load_gold,read,resamples,rowkey,sha,table


def plan():
    frozen(DIR/"high_confidence_plan.json",jsbytes(dict(
        definition="Original semantic winner p >= .90 vs < .90 crossed with any loss in the ten balanced menus vs retained in every menu.",
        contrasts="Within each confidence stratum, estimate error rate difference for unstable minus stable original winners. Question-level resampling stratified by confirm/reserve panel. Missing estimates for empty cells. Wilson intervals on individual cells.",
        code_sha256=sha256(Path(__file__).read_bytes()).hexdigest())))


def evaluate():
    from scipy.stats import binomtest
    spec=json.loads((DIR/"high_confidence_plan.json").read_text())
    assert spec["code_sha256"]==sha(Path(__file__))
    manifest=json.loads((DIR/"blind_manifest.json").read_text())
    assert manifest["blind_sha256"]==sha(DIR/"blind.jsonl")
    records=read(DIR/"blind.jsonl")
    keys=load_gold(OUT/"labels.jsonl")
    out=[];contrasts=[]
    for ds in TASKS:
        stages=("confirm","reserve","main","external") if ds=="AQuA-RAT" else ("confirm","reserve","main")
        for stage in stages:
            qs=[r for r in records if r["dataset"]==ds and (r["split"] in ("confirm","reserve") if stage=="main" else r["split"]==stage)]
            w=resamples(qs);p=np.array([r["original_p"][r["a"]] for r in qs])
            flip=np.array([r["features"][4]<1 for r in qs]); y=np.array([r["pool"][r["a"]]!=keys[rowkey(r)] for r in qs])
            for name,cut in (("p>=0.9",p>=.90),("p<0.9",p<.90)):
                rates={}
                for state,mask in (("unstable",cut&flip),("stable",cut&~flip)):
                    n=int(mask.sum());err=int((mask&y).sum())
                    wilson=binomtest(err,n).proportion_ci(method="wilson") if n else (None,None)
                    out.append(dict(dataset=ds,split=stage,original_confidence=name,ten_view_behavior=state,
                                n=n,errors=err,error_rate=err/n if n else None,error_ci_low=wilson[0],error_ci_high=wilson[1],
                                average_original_p=float(p[mask].mean()) if n else None))
                    den=w@mask
                    rates[state]=(w@(mask&y))/np.where(den>0,den,np.nan)
                diff=rates["unstable"]-rates["stable"]
                lo,hi=ci(diff[1:])
                contrasts.append(dict(dataset=ds,split=stage,original_confidence=name,
                                      unstable_minus_stable_error=diff[0] if np.isfinite(diff[0]) else None,
                                      ci_low=lo,ci_high=hi))
    table(DIR/"confidence_by_stability.csv",out);table(DIR/"confidence_by_stability_contrasts.csv",contrasts)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=("plan","evaluate"))
    {"plan":plan,"evaluate":evaluate}[ap.parse_args().action]()
