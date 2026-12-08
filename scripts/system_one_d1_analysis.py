"""Score the complete, fixed probe matrix locally without modifying probes."""
import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/"results/system_one_d123_20261202"
D1=RUN/"d1"


def read(p):
    return [json.loads(x) for x in p.read_bytes().splitlines() if x.strip()]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save_csv(path,data):
    with path.open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)


def wilson(k,n):
    if not n:
        return None,None
    p=k/n
    z=1.95996398454005
    se=z*math.sqrt((p*(1-p)+z*z/(4*n))/n)
    den=1+z*z/n
    return max(0.,(p+z*z/(2*n)-se)/den),min(1.,(p+z*z/(2*n)+se)/den)


def paired(w,v):
    d=w.astype(float)-v.astype(float)
    draws=np.random.default_rng(20261202).integers(0,len(d),size=(4000,len(d)))
    low,high=np.quantile(d[draws].mean(1),[.025,.975])
    return dict(n=len(d),left_correct=int(w.sum()),right_correct=int(v.sum()),
                delta=float(d.mean()),lower=float(low),upper=float(high),
                left_only=int((d>0).sum()),right_only=int((d<0).sum()))


def plot(metrics):
    fig,axes=plt.subplots(2,3,figsize=(11,7),layout="constrained")
    for i,s in enumerate(("confirm","ood")):
        for j,loc in enumerate(("operation","decision","option_mean")):
            ax=axes[i,j]
            matrix=np.empty((5,4),float)
            for y,layer in enumerate((0,8,16,24,32)):
                for x,t in enumerate(("early_op1","middle_op4","late_op7","final_op8")):
                    record,=[r for r in metrics if r["split"]==s and r["variant"]=="original" and
                             r["location"]==loc and r["layer"]==layer and r["architecture"]=="linear" and
                             r["supervision"]=="true" and r["subgroup"]=="all" and r["target"]==t]
                    matrix[y,x]=record["accuracy"]
            sim=ax.imshow(matrix,aspect="auto",vmin=0,vmax=1,cmap="Blues")
            for y,x in np.ndindex(matrix.shape):
                ax.text(x,y,f"{matrix[y,x]:.0%}",ha="center",va="center",
                        color="white" if matrix[y,x]>.55 else "#182d42",fontsize=9)
            ax.set_xticks(range(4),["Op 1","Op 4","Op 7","Final"])
            ax.set_yticks(range(5),["Embed","8","16","24","32"])
            ax.set_title(f"{'Confirmation' if i==0 else 'Held-out compositions'} · {loc.replace('_',' ')}")
    fig.colorbar(sim,ax=axes,shrink=.7,label="Exact state accuracy")
    fig.savefig(D1/"linear_state_heatmap.png",dpi=180)
    plt.close(fig)


def main():
    plan=json.loads((D1/"fit_protocol.json").read_bytes())
    configs=plan["configs"]
    targets=plan["targets"]
    name_index={r["name"]:i for i,r in enumerate(configs)}
    train=read(RUN/"labels/train.jsonl")
    majority=np.array([np.bincount(col,minlength=10).argmax() for col in np.array([
        [*r["state_values"],r["final_value"]] for r in train]).T])
    splits=("dev","confirm","ood","variants_dev","variants_confirm")
    metrics,comparisons,robust,base_counts=[],[],[],[]
    original={}
    report=dict(n_probes=len(configs),targets=targets,majority=majority.tolist(),prediction_audits={})
    for split in splits:
        items=read(D1/"predictions"/(split+".jsonl"))
        labs={(r["dataset"],r["qid"]):r for r in read(RUN/"labels"/(split+".jsonl"))}
        assert len(items)==len(labs)==len({r["qid"] for r in items})
        labels=[labs[r["dataset"],r["qid"]] for r in items]
        y=np.array([[*r["state_values"],r["final_value"]] for r in labels])
        codes=np.array([r["predicted_values"] for r in items])
        logit_file=D1/"predictions"/(split+".npz")
        audit=json.loads((D1/"predictions"/(split+".audit.json")).read_bytes())
        assert not audit["labels_read"] and sha(logit_file)==audit["logits_sha256"]
        assert np.array_equal(np.load(logit_file)["logits"].argmax(-1),codes)
        correct=codes==y[:,None,:]
        native=np.array([r["native_prediction"] in l["gold"] for r,l in zip(items,labels)])
        all_idx=np.arange(len(y))
        if not split.startswith("variants"):
            original[split]={r["base_id"]:(codes[i].copy(),y[i].copy()) for i,r in enumerate(items)}
        for variant in sorted({r["variant"] for r in items}):
            vids=all_idx[[r["variant"]==variant for r in items]]
            for maskname,ids in (("all",vids),("native_correct",vids[native[vids]]),("native_wrong",vids[~native[vids]])):
                n=len(ids)
                if not n:
                    continue
                tally=correct[ids].sum(axis=0)
                for cfg_idx,cfg in enumerate(configs):
                    for t_idx,t in enumerate(targets):
                        k=int(tally[cfg_idx,t_idx]);lo,hi=wilson(k,n)
                        metrics.append(dict(split=split,variant=variant,subgroup=maskname,**cfg,target=t,
                            n=n,correct=k,accuracy=k/n,ci_low=lo,ci_high=hi))
            for j,t in enumerate(targets):
                k=int((y[vids,j]==majority[j]).sum())
                base_counts.append(dict(split=split,variant=variant,target=t,majority_value=int(majority[j]),n=len(vids),
                                        majority_correct=k,accuracy=k/len(vids),native_correct=int(native[vids].sum())))
            if split.startswith("variants"):
                parent=original[split.removeprefix("variants_")]
                ref=np.stack([parent[items[i]["base_id"]][0] for i in vids])
                assert np.array_equal(np.stack([parent[items[i]["base_id"]][1] for i in vids]),y[vids])
                for k,cfg in enumerate(configs):
                    for j,t in enumerate(targets):
                        orig=ref[:,k,j]; now=codes[vids,k,j]; gold=y[vids,j]
                        robust.append(dict(split=split,variant=variant,**cfg,target=t,n=len(vids),
                            unchanged=int((orig==now).sum()),original_correct=int((orig==gold).sum()),
                            perturbed_correct=int((now==gold).sum()),repaired=int(((orig!=gold)&(now==gold)).sum()),
                            broken=int(((orig==gold)&(now!=gold)).sum())))
            else:
                left="operation_32_linear_true"
                for right in ("operation_0_linear_true","surface_prefix_None_linear_true","operation_32_linear_shuffled"):
                    for j,t in enumerate(targets):
                        comparisons.append(dict(split=split,left=left,right=right,target=t,**paired(
                            correct[vids,name_index[left],j],correct[vids,name_index[right],j])))
        report["prediction_audits"][split]=dict(n=len(y),native_correct=int(native.sum()),
            raw_logits_sha256=sha(logit_file),predictions_sha256=sha(D1/"predictions"/(split+".jsonl")),
            label_sha256=sha(RUN/"labels"/(split+".jsonl")))
    save_csv(D1/"state_metrics.csv",metrics)
    save_csv(D1/"primary_paired.csv",comparisons)
    save_csv(D1/"paired_perturbations.csv",robust)
    save_csv(D1/"majority.csv",base_counts)
    plot(metrics)
    report["model_sha256"]={p.name:sha(p) for p in sorted((D1/"models").glob("*.pt"))}
    assert len(report["model_sha256"])==len(configs)
    (D1/"score_audit.json").write_text(dumps(report),encoding="utf8")


def dumps(obj):
    return json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+"\n"


if __name__=="__main__":
    main()
