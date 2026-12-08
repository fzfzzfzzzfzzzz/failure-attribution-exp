"""Draw the common-item domain matrix and paired native-math loop curves."""
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

ROOT=Path("results/system_one_math_20261203")
DATA=Path("data/processed/system_one_math_20261203")
def label(s):
    return {"kev-0.8b":"Kev-0.8B","kev-4b":"Kev-4B","kev-9b":"Kev-9B","kev-27b":"Kev-27B",
            "sansi-1.4b":"SanSi-1.4B","sansi-2.6b":"SanSi-2.6B","clef-flash":"Clef-Flash",
            "clef":"Clef-27B","jeff-4b":"Jeff-4B","jeva-4b":"Jeva-4B","laya":"Laya",
            "tacit-1.7b":"Tacit-1.7B","decider-flash":"Decider Flash","jevk5-4b":"JevK5-4B",
            "lev-1.4b":"Lev-1.4B"}.get(s,s)


def figures():
    details=list(csv.DictReader((ROOT/"rankings/domains.csv").open(encoding="utf-8-sig")))
    rows=[r for r in details if r["panel"]=="core" and r["family"]=="decision"]
    models=sorted(set(r["model"] for r in rows),key=lambda m:-sum(float(r["accuracy"]) for r in rows if r["model"]==m))
    datasets=sorted(set(r["benchmark"] for r in rows))
    lookup={(r["model"],r["benchmark"]):float(r["accuracy"]) for r in rows}
    n=sum(int(r["n"]) for r in rows if r["model"]==models[0])
    matrix=np.array([[100*lookup[m,d] for d in datasets] for m in models])
    fig,ax=plt.subplots(figsize=(10.8,2.8+len(models)*.38),layout="constrained")
    im=ax.imshow(matrix,aspect="auto",cmap="Blues",vmin=0,vmax=100)
    for iy,vals in enumerate(matrix):
        for ix,v in enumerate(vals):
            ax.text(ix,iy,f"{v:.0f}",ha="center",va="center",color="white" if v>=60 else "#12283d",fontsize=9)
    ax.set(xticks=range(len(datasets)),yticks=range(len(models)),yticklabels=[label(m) for m in models],
           title=f"Native mathematics accuracy (%)  |  {n} common questions")
    captions=[d if d=="MMLU-Pro-Math" else d.replace("MMLU-","").replace("_"," ").replace("elementary mathematics","elementary math") for d in datasets]
    ax.set_xticklabels(captions,rotation=31,ha="right")
    fig.colorbar(im,ax=ax,label="Accuracy (%)",shrink=.72)
    fig.savefig(ROOT/"analysis/native_domains.png",dpi=170)
    plt.close(fig)
    panels={}
    for name in ["compact","core"]:
        panels[name]={r["item_id"] for r in map(json.loads,(DATA/(name+".jsonl")).read_bytes().splitlines()) if r["group"]=="native_math" and r["variant"]=="original"}
    trajectories=defaultdict(dict)
    manifests=json.loads((ROOT/"analysis/runs.json").read_bytes())["selected"]["main"]
    for entry in manifests:
        if entry["arm"][2] is None:
            continue
        f=Path(entry["analysis_file"])
        for r in map(json.loads,f.read_bytes().splitlines()):
            if r.get("loop_probabilities") and r["item_id"] in panels["core"]:
                trajectories[r["model"]][r["item_id"]]=r
    fig,axes=plt.subplots(1,2,figsize=(9.3,4.5),layout="constrained",sharey=True)
    for ax,(name,ids) in zip(axes,panels.items()):
        for model,rs in sorted(trajectories.items()):
            if not ids<=rs.keys():continue
            steps=len(rs[next(iter(ids))]["loop_probabilities"])
            accuracy=[np.mean([np.argmax(rs[q]["loop_probabilities"][t])==rs[q]["gold"] for q in ids]) for t in range(steps)]
            ax.plot(range(1,steps+1),100*np.array(accuracy),marker="o",linestyle="--" if model.startswith("ouro") else "-",label=label(model))
        ax.set(xlabel="Recurrent passes",xticks=range(1,9),title=f"{name.capitalize()} panel (n={len(ids)})",ylim=(0,100))
        ax.grid(axis="y",alpha=.2)
        if ax.lines: ax.legend(fontsize=8)
    axes[0].set_ylabel("Native mathematics accuracy (%)")
    fig.savefig(ROOT/"analysis/loop_accuracy.png",dpi=170)
    plt.close(fig)
    with (ROOT/"analysis/main/strata.csv").open(encoding="utf-8-sig") as file:
        strata=[r for r in csv.DictReader(file) if r["benchmark"]=="RegisterMod10-D46" and
                r["shape"]=="chain" and r["mode"]=="decision"]
    fig,axes=plt.subplots(1,3,figsize=(10.9,4.2),layout="constrained")
    chosen=["kev-4b","kev-9b","kev-27b","clef-flash","clef","sansi-2.6b"]
    for model,marker,color in zip(chosen,["o","s","^","D","v","P"],plt.get_cmap("tab10").colors):
        block=sorted([r for r in strata if r["model"]==model and int(r["n"])==12],key=lambda r:int(r["depth"]))
        if not block:
            continue
        for ax,metric in zip(axes,["accuracy","confidence","p50_ms"]):
            vals=[(int(r["depth"]),float(r[metric])) for r in block if r[metric]!=""]
            if metric=="p50_ms":
                if not vals or vals[0][0]!=1 or not vals[0][1]:
                    continue
                denom=vals[0][1]
                vals=[(d,y/denom) for d,y in vals]
            if vals:
                ax.plot(*zip(*vals),marker=marker,color=color,lw=1.3,alpha=.90,label=label(model))
    for ax,title in zip(axes,["Accuracy","Mean confidence","Median latency / depth 1"]):
        ax.set(xlabel="Dependency depth",ylabel=title,xticks=[1,2,4,8])
        ax.grid(axis="y",alpha=.20)
    for ax in axes[:2]:
        ax.set_ylim(-.03,1.03)
    low,high=axes[2].get_ylim()
    axes[2].set_ylim(min(.9,low),max(1.1,high))
    axes[2].axhline(1,color="0.55",lw=.75,ls="--",zorder=0)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncols=3,frameon=False,fontsize=8)
    fig.suptitle("Register arithmetic chains  |  12 questions per depth")
    fig.savefig(ROOT/"analysis/controlled_depth.png",dpi=170)
    plt.close(fig)


if __name__=="__main__":
    figures()
