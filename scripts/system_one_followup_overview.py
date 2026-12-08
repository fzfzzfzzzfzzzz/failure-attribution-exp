"""Plot the preregistered endpoints from the three completed follow-up studies."""
import csv
import json

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from system_one_followup_common import RESULT


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def plot():
    figure,axes=plt.subplots(1,3,figsize=(14,4.7),layout="constrained",gridspec_kw={"width_ratios":[1.2,1,1.1]})
    colors={"clef":"#287997","kev-27b":"#b65a24"}
    est=read(RESULT/"e1/estimates.csv")
    tops=["one_step","two_step_chain","three_step_chain","three_op_merge"]
    ax=axes[0]
    for m,name in [("clef","Clef-27B"),("kev-27b","Kev-27B")]:
        for metric,axis in [("op_both","operation"),("binding_both","binding")]:
            ys=[next(float(r["mean"])*100 for r in est if (r["model"],r["hint"],r["topology"],r["metric"])==(m,"correct",t,metric)) for t in tops]
            ax.plot(range(4),ys,label=name+" / "+axis,color=colors[m],marker="o" if axis=="binding" else "s",
                    ls="--" if axis=="binding" else "-",lw=1.6)
    ax.set(xticks=range(4),xticklabels=["One\nstep","Two-step\nchain","Three-step\nchain","Three-op\nmerge"],
           ylabel="Both members correct (%)",title="A   Correct checkpoint supplied",ylim=(-3,104))
    ax.legend(frameon=False,fontsize=8)
    ax=axes[1]
    data=json.loads((RESULT/"sansi/summary.json").read_bytes())
    for offset,group,name,c in [(-.09,"native_math","Native math","#287997"),(.09,"controlled","Register math","#b65a24")]:
        vals=[data[ph+"_sansi-2.6b"][group] for ph in ("discovery","validation")]
        y=np.array([v["delta_macro"] for v in vals])*100
        ci=np.array([v["ci"] for v in vals])*100
        ax.errorbar(np.arange(2)+offset,y,yerr=np.array([y-ci[:,0],ci[:,1]-y]),color=c,marker="o",capsize=3,ls="none",label=name)
    ax.axhline(0,color="0.58",ls="--",lw=.8)
    ax.set(xticks=[0,1],xticklabels=["Discovery","Validation"],xlim=(-.45,1.45),
           ylabel="T8 minus T6 accuracy (pp)",title="B   SanSi-2.6B")
    ax.legend(frameon=False,fontsize=8)
    ax=axes[2]
    pairs=read(RESULT/"e3/paired.csv")
    pos=np.array([1,0])
    ax.axvspan(-3,3,color="#ecf0f3")
    ax.axvline(0,color="0.58",ls="--",lw=.8)
    for panel,label,offset,marker,color in [("all","Full (1,815)",.1,"o","#287997"),("strict","Strict (1,590)",-.1,"s","#b65a24")]:
        sub=[r for r in pairs if r["panel"]==panel and r["primary"]=="True"]
        x=np.array([float(r["macro_delta"])*100 for r in sub])
        low=np.array([float(r["family97_5_low"])*100 for r in sub])
        high=np.array([float(r["family97_5_high"])*100 for r in sub])
        ax.errorbar(x,pos+offset,xerr=[x-low,high-x],marker=marker,color=color,capsize=4,ls="none",label=label)
    ax.legend(frameon=False,fontsize=8,loc="upper right")
    ax.set(yticks=pos,yticklabels=["Clef-27B\nminus Flash","Kev-27B\nminus 9B"],ylim=(-.7,1.7),
           xlabel="Ten-benchmark macro difference (pp)",title="C   Native holdout")
    for a in axes[:2]:
        a.grid(axis="y",alpha=.18)
    ax.grid(axis="x",alpha=.18)
    figure.savefig(RESULT/"overview.png",dpi=190)
    plt.close(figure)


if __name__=="__main__":
    plot()
