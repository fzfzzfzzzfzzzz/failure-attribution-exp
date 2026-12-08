"""Plot error among original winners using fixed retained-A deletion bins."""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from scipy.stats import binomtest

from kev4b_signal_analysis import DEST
from kev4b_signal_design import OUT


def main():
    fig,axes=plt.subplots(1,2,figsize=(9.8,4.3),sharey=True)
    bins=["zero","(0,0.5]","(0.5,1]"]
    cohorts=[("Development",DEST/"oof","#738395"),
             ("Confirmation",DEST/"new_wave1/confirm","#00796b"),
             ("Reserve",DEST/"new_wave1/reserve","#b05226")]
    for ax,ds in zip(axes,("AQuA-RAT","CommonsenseQA")):
        for k,(name,path,color) in enumerate(cohorts):
            with (path/"risk_bins.csv").open(newline="",encoding="utf-8-sig") as f:
                data={r["bin"]:r for r in csv.DictReader(f) if r["dataset"]==ds and r["mode"]=="D"}
            x,y,lo,hi=[],[],[],[]
            for i,b in enumerate(bins):
                if b not in data:
                    continue
                n=int(data[b]["n"])
                wrong=int(data[b]["original_errors"])
                if n:
                    p=wrong/n
                    ci=binomtest(wrong,n).proportion_ci(.95,method="wilson")
                    x.append(i+(k-1)*.16)
                    y.append(p)
                    lo.append(max(0,p-ci.low))
                    hi.append(max(0,ci.high-p))
            ax.errorbar(x,y,yerr=[lo,hi],label=name,fmt=["o","s","D"][k],color=color,ms=5,
                        capsize=3,lw=1.2)
        ax.set_title(ds,loc="left",weight="bold")
        ax.set_xticks([0,1,2],["0 of 4","1–2 of 4","3–4 of 4"])
        ax.set_xlim(-.4,2.4)
        ax.set_ylim(-.025,1.025)
        ax.yaxis.set_major_formatter(PercentFormatter(1.))
        ax.grid(axis="y",alpha=.18)
        ax.spines[["top","right"]].set_visible(False)
        ax.set_xlabel("Menus in which the original winner loses")
    axes[0].set_ylabel("Original answer error rate")
    h,l=axes[0].get_legend_handles_labels()
    fig.legend(h,l,loc="upper center",ncol=3,frameon=False,bbox_to_anchor=(.5,.95))
    fig.suptitle("Error after deleting one other option",x=.075,y=1.,ha="left",weight="bold",size=15)
    fig.subplots_adjust(left=.075,right=.985,top=.76,bottom=.17,wspace=.12)
    fig.text(.075,.025,"Each point summarizes distinct questions. Whiskers show 95% Wilson intervals.",size=9,color="#4a5360")
    fig.savefig(OUT/"original_error_by_deletion.png",dpi=180,bbox_inches="tight",pad_inches=.12)
    plt.close(fig)


if __name__=="__main__":
    main()
