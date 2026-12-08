"""Top-choice calibration on fresh questions, raw and calibrated by old-only temperature."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from scipy.stats import binomtest

from kev4b_probability_design import OUT, read, rowkey
from kev4b_signal_analysis import gold_table


def main():
    assert (OUT/"model/evaluation.json").is_file()
    rows=read(OUT/"model/blind.jsonl")
    gold=gold_table(OUT/"labels.jsonl")
    bins=np.array([.2,.4,.6,.8,.9,1.+1e-9])
    fig,axs=plt.subplots(1,2,figsize=(9.5,4.8),sharex=True,sharey=True)
    for ax,ds in zip(axs,("AQuA-RAT","CommonsenseQA")):
        qs=[q for q in rows if q["dataset"]==ds and q["split"] in ("confirm","reserve")]
        assert len(qs)==128
        ax.plot([.19,1.],[.19,1.],ls="--",color="#a0a6ac",lw=1.3)
        for method,label,color,marker in (("original","Raw probability","#bc582d","o"),
                                         ("temp_original","Calibrated on old questions","#007a75","s")):
            top=np.array([max(q["probabilities"][method]) for q in qs])
            ok=np.array([q["answers"][method]==gold[rowkey(q)] for q in qs])
            xs,ys,lo,hi=[],[],[],[]
            for a,b in zip(bins,bins[1:]):
                take=(top>=a)&(top<b)
                n=int(take.sum())
                if n==0:
                    continue
                k=int(ok[take].sum())
                p=k/n
                ci=binomtest(k,n).proportion_ci(.95,method="wilson")
                xs.append(top[take].mean())
                ys.append(p)
                lo.append(max(0.,p-ci.low))
                hi.append(max(0.,ci.high-p))
            ax.errorbar(xs,ys,yerr=[lo,hi],marker=marker,ls="-",lw=1,ms=5,capsize=3,color=color,label=label)
        ax.set_title(ds,loc="left",weight="bold")
        ax.xaxis.set_major_formatter(PercentFormatter(1.))
        ax.yaxis.set_major_formatter(PercentFormatter(1.))
        ax.set_xlim(.17,1.025)
        ax.set_ylim(-.015,1.035)
        ax.set_xticks([.2,.4,.6,.8,1.])
        ax.set_xlabel("Mean predicted top-choice probability")
        ax.grid(axis="y",alpha=.17)
        ax.spines[["top","right"]].set_visible(False)
    axs[0].set_ylabel("Fraction of top choices correct")
    fig.suptitle("How well does KEV confidence match observed accuracy?",x=.06,y=.99,ha="left",size=15,weight="bold")
    fig.legend(*axs[0].get_legend_handles_labels(),ncol=2,frameon=False,loc="upper center",bbox_to_anchor=(.51,.945))
    fig.subplots_adjust(top=.77,bottom=.20,left=.08,right=.98,wspace=.12)
    fig.text(.055,.048,"128 new questions per task. Each point is a confidence bin. Bars show 95% Wilson intervals.",size=9,color="#4d5660")
    fig.text(.055,.008,"The diagonal is perfect calibration. Both curves score the same top answer for each question.",size=9,color="#4d5660")
    fig.savefig(OUT/"confidence_reliability.png",bbox_inches="tight",dpi=180,pad_inches=.12)
    plt.close(fig)


if __name__=="__main__":
    main()
