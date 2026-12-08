"""Plot paired accuracies against each intervention's own equal-query control."""
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from kev4b_three_design import OUT


def main():
    with (OUT/"three_paired.csv").open(encoding="utf-8-sig",newline="") as f:
        pairs={(r["dataset"],r["method"],r["reference"]):r for r in csv.DictReader(f) if r["split"]=="all"}
    arms=[("deletion","perm_deletion","Deletion"),
          ("bystander","perm_bystander","Swap other options"),
          ("labels","perm_labels","Rotate labels"),
          ("label_mean","perm_labels","Average rotated labels"),
          ("joint","perm_joint","Combined model")]
    fig,axes=plt.subplots(1,2,figsize=(9.2,4.0),sharex=True,sharey=True)
    for ds,ax,col in zip(("AQuA-RAT","CommonsenseQA"),axes,("#007d72","#a05026")):
        for j,(method,ctrl,_) in enumerate(arms):
            r=pairs[ds,method,ctrl]
            x,lo,hi=[100*float(r[k]) for k in ("acc_delta","acc_lo","acc_hi")]
            ax.plot((lo,hi),(j,j),color=col,lw=2,solid_capstyle="round")
            ax.scatter(x,j,color=col,s=40,zorder=3)
        ax.axvline(0,color="#525965",ls="--",lw=1)
        ax.set_title(ds,loc="left",weight="bold")
        ax.grid(axis="y",color="#eee",lw=1)
        ax.set_axisbelow(True)
        ax.set_yticks(range(len(arms)),[a[2] for a in arms])
        ax.spines[["top","right","left"]].set_visible(False)
    axes[0].set_ylim(len(arms)-.55,-.55)
    fig.suptitle("Accuracy gain over equal-budget option reordering",x=.04,y=.98,ha="left",size=15,weight="bold")
    fig.supxlabel("Difference in percentage points",y=.12,fontsize=10)
    fig.text(.04,.035,"96 new questions per task. Bars show paired 95% bootstrap intervals.",fontsize=9,color="#505461")
    fig.subplots_adjust(left=.22,bottom=.23,right=.98,top=.79,wspace=.15)
    fig.savefig(OUT/"paired_accuracy.png",dpi=175,bbox_inches="tight",pad_inches=.14)
    plt.close(fig)


if __name__=="__main__":
    main()
