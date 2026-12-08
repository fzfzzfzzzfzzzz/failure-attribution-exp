"""Reliability diagram for the same original winner under two probability estimates."""
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest

from kev4b_probability_calibration import DIR,TASKS


def plot():
    with (DIR/"reliability.csv").open(encoding="utf8",newline="") as stream:
        rows=[r for r in csv.DictReader(stream) if r["split"]=="main" and r["subject"]=="original_winner" and int(r["n"])>0]
    fig,axes=plt.subplots(1,2,figsize=(9.5,4.8),sharey=True)
    for ax,ds in zip(axes,TASKS):
        ax.plot([0,1],[0,1],"--",lw=1,color="#8b8d91")
        for method,label,c,m in (("original","Original probability","#15515f","o"),
                                 ("orthogonal_mean","Mean of 10 menus","#bd5a24","s")):
            rs=[r for r in rows if r["dataset"]==ds and r["method"]==method]
            if not rs:
                continue
            p=np.array([float(r["mean_p"]) for r in rs])
            y=np.array([float(r["empirical_rate"]) for r in rs])
            n=np.array([int(r["n"]) for r in rs])
            ab=np.array([binomtest(int(r["correct"]),int(r["n"])).proportion_ci(method="wilson") for r in rs])
            ax.errorbar(p,y,yerr=np.maximum(0.,np.stack((y-ab[:,0],ab[:,1]-y))),color=c,fmt="none",
                        elinewidth=.85,alpha=.45,capsize=2.5,zorder=2)
            ax.plot(p,y,color=c,linewidth=1,alpha=.7)
            ax.scatter(p,y,s=18+4*np.sqrt(n),marker=m,edgecolor="white",linewidth=.55,color=c,label=label,zorder=3)
        ax.set_title(f"{ds}  ·  128 new questions",fontsize=11)
        ax.set(xlim=(0,1.025),ylim=(-.012,1.025),xlabel="Mean reported probability in bin")
        ax.set_xticks(np.linspace(0,1,6)); ax.set_yticks(np.linspace(0,1,6))
        ax.set_aspect("equal");ax.grid(alpha=.15)
        ax.spines[["right","top"]].set_visible(False)
    axes[0].set_ylabel("Fraction of original answers correct")
    h,l=axes[1].get_legend_handles_labels()
    fig.legend(h,l,loc="lower center",bbox_to_anchor=(.5,.075),ncol=2,frameon=False,fontsize=9)
    fig.suptitle("Calibration of the original first choice",weight="bold",fontsize=14)
    fig.subplots_adjust(left=.09,right=.98,top=.84,bottom=.24,wspace=.2)
    fig.text(.5,.035,"Fixed probability bins. Marker area grows with sample size. Bars show 95% Wilson intervals.",ha="center",fontsize=8.5,color="#4a5361")
    fig.savefig(DIR/"reliability.png",dpi=180,bbox_inches="tight",pad_inches=.1)
    plt.close(fig)


if __name__=="__main__":
    plot()
