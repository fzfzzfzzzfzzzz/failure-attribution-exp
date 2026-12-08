"""Render the study's static figures from audited per-item summaries."""
import csv
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from system_one_recovery_score import RUN
from kev_menu_paired_prepare import read_rows


def table(path):
    with (RUN/path).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def finish(fig, path):
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    plots=RUN/"figures"
    plots.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.titlesize":12,"axes.titleweight":"bold","legend.frameon":False})
    colors=["#28547a","#ae542a","#277566","#7c5489","#797f85"]
    measures=table("analysis/metrics.csv")
    primary={(r["method"],r["dataset"],r["split"]):r for r in measures}
    conf=table("confirmation_budget_scores/metrics.csv")
    costs={r["method"]:r for r in table("live_route/policy_metrics.csv") if r["dataset"]=="ALL"}
    fig,ax=plt.subplots(1,2,figsize=(12.1,4.2),layout="constrained")
    arms=["E0","E6","E1","E2","E2-long"]
    labels=["KEV","Tree","Base letters","Base 640","Base 1,536"]
    x=np.arange(len(arms))
    for i,ds in enumerate(["AQuA-RAT","CommonsenseQA"]):
        correct=[int(next(r["correct"] for r in conf if r["method"]==a and r["dataset"]==ds)) for a in arms]
        bars=ax[0].bar(x+(.18 if i else -.18),correct,.34,label=ds,color=colors[i])
        ax[0].bar_label(bars,fontsize=8,padding=2)
    ax[0].set(xticks=x,xticklabels=labels,ylim=(0,54),ylabel="Correct answers out of 48",
              title="Independent confirmation by task")
    ax[0].legend(loc="upper left",ncol=2,fontsize=9)
    offsets={"native":(6,9),"online":(3,-19),"generated":(-8,-19),"always_fallback":(-5,9)}
    for i,(p,label) in enumerate([("native","KEV"),("online","Live router"),("generated","Base 640"),
                                   ("always_fallback","Always call + keep KEV if invalid")]):
        r=costs[p]
        pos=(float(r["mean_seconds"]),int(r["correct"]))
        ax[1].scatter(*pos,color=colors[i],s=65,marker="o" if p!="always_fallback" else "D")
        ax[1].annotate(label,pos,xytext=offsets[p],textcoords="offset points",fontsize=8.5,
                       ha="right" if p in ("always_fallback","generated") else "left")
    # The dashed frontier only concerns these measured system configurations.
    frontier=[]; highest=-1
    for r in sorted(costs.values(),key=lambda v:float(v["mean_seconds"])):
        if int(r["correct"])>highest:
            highest=int(r["correct"])
            frontier.append((float(r["mean_seconds"]),highest))
    ax[1].plot(*zip(*frontier),color="#808080",ls="--",lw=1,zorder=0)
    ys=[int(r["correct"]) for r in costs.values()]
    ax[1].set(xscale="log",xlim=(.16,48),ylim=(min(ys)-2,max(ys)+2.5),ylabel="Correct answers out of 28",
              xlabel="Mean seconds per question (log scale)",title="Accuracy and singleton inference cost")
    for axis in ax:
        axis.grid(axis="y",alpha=.2)
    finish(fig,plots/"confirmation_and_cost.png")

    fig,ax=plt.subplots(2,2,figsize=(11.8,7.4),layout="constrained")
    scored=read_rows(RUN/"panel_budget_scores/scored.jsonl")
    for i,name in enumerate(("E0","E2","E2-long","E4")):
        tally=Counter(int(r["qid"].split("-")[1]) for r in scored if r["method"]==name and
                      r["split"]=="evaluation" and r["dataset"]=="RegisterMod10" and r["correct"])
        correct=[tally[d] for d in (1,2,4,8)]
        ax[0,0].bar(np.arange(4)+(i-1.5)*.19,correct,.18,label=name,color=colors[i])
    ax[0,0].set(xticks=range(4),xticklabels=["1","2","4","8"],ylim=(0,2.75),yticks=[0,1,2],
                xlabel="Dependency depth",ylabel="Correct out of 2 per depth",title="Fixed-length register tasks")
    ax[0,0].legend(ncol=4,fontsize=8,loc="upper center")
    for i,(typ,marker,offset) in enumerate((("period","o",-.035),("newline","x",.035))):
        vals=[int(primary[name,"ALL","evaluation"]["correct"]) for name in
              ["B1_0",*[f"B1_{typ}_{n}" for n in (1,4,16)]]]
        ax[0,1].plot(np.arange(4)+offset,vals,marker=marker,label=typ,color=colors[i],ls="--" if i else "-")
    ax[0,1].set(xticks=range(4),xticklabels=["0","1","4","16"],ylim=(8,11),yticks=[8,9,10,11],
                xlabel="Added positions",ylabel="Correct out of 28",title="Frozen scratchpad and matched filler")
    ax[0,1].legend()
    for i,(pos,name) in enumerate((("fill","Fixed filler"),("h","Hidden feedback"),("greedy","Greedy token"))):
        vals=[int(primary[a,"ALL","evaluation"]["correct"]) for a in ("struct_native",f"B2_{pos}1",f"B2_{pos}2")]
        ax[1,0].plot(np.arange(3)+(i-1)*.035,vals,marker=("o","x","^")[i],color=colors[i],label=name)
    ax[1,0].set(xticks=[0,1,2],ylim=(8,12),yticks=[8,9,10,11,12],xlabel="Feedback rounds",
                ylabel="Correct out of 28",title="Recurrent controls at matched call counts")
    ax[1,0].legend(ncol=3,fontsize=8)
    rows=[r for r in read_rows(RUN/"analysis/behavior.jsonl") if r["split"]=="evaluation"]
    mat=np.zeros((2,2),int)
    for r in rows:
        mat[int(r["E0_correct"]),int(r["E2_correct"])]+=1
    ax[1,1].imshow(mat,cmap="Blues",aspect="auto",vmin=0,vmax=20)
    for i in range(2):
        for j in range(2):
            ax[1,1].text(j,i,str(mat[i,j]),ha="center",va="center",fontsize=19,color="white" if mat[i,j]>10 else "#174167")
    ax[1,1].set(xticks=[0,1],xticklabels=["Wrong / invalid","Correct"],yticks=[0,1],yticklabels=["Wrong","Correct"],
                xlabel="Bare base, 640 tokens",ylabel="Native KEV",title="Paired outcomes on the same 28 items")
    finish(fig,plots/"mechanism_ablations.png")


if __name__=="__main__":
    main()
