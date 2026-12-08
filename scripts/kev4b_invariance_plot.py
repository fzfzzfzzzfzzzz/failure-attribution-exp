"""Plot the frequency of answer changes and the risk of the original answer being wrong."""
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

from kev4b_invariance_mechanism import BASE


def wilson(k,n):
    z=1.96
    center=(k+z*z/2)/(n+z*z)
    half=z*np.sqrt(k*(n-k)/n+z*z/4)/(n+z*z)
    return [(center-half)*100,(center+half)*100]


def main():
    fonts=Path(os.environ.get("WINDIR","C:/Windows"))/"Fonts"
    path=fonts/"msyh.ttc"
    if path.exists():
        font_manager.fontManager.addfont(str(path))
        plt.rcParams["font.family"]=font_manager.FontProperties(fname=str(path)).get_name()
    plt.rcParams["axes.unicode_minus"]=False
    data=json.loads((BASE/"mechanism/summary.json").read_bytes())
    tasks=["AQuA-RAT","CommonsenseQA","ExactMath5"]
    names=["AQuA 数学 · 320 题","CommonsenseQA 常识 · 320 题","可验算数学 · 400 题"]
    source=[("word","指令换说法（3 次）"),("format","题干排版或重复（2 次）"),
            ("sham","意见未指名（2 次）"),("focus","赞成或质疑指定候选（10 次）")]
    fig,axes=plt.subplots(1,3,figsize=(13.5,4.7),sharey=True)
    for ax,ds,title in zip(axes,tasks,names):
        for i,(key,_) in enumerate(source):
            r=data[ds]["perturbations"][key]
            for yoff,k,n,color,label in [(-.12,r["errors_stable"],r["stable"],"#22659b","原答一直第一"),
                         (.12,r["errors_changed"],r["any_change"],"#b7482d","原答至少一次丢掉第一")]:
                if not n:continue
                pct=100*k/n;lo,hi=wilson(k,n)
                ax.errorbar(pct,i+yoff,xerr=[[max(0,pct-lo)],[max(0,hi-pct)]],fmt="o",ms=6,capsize=3,
                            elinewidth=1.4,color=color,label=label if i==0 else None)
        ax.set(yticks=np.arange(len(source)),yticklabels=[x[1] for x in source],xlim=(-1,101),xticks=np.arange(0,101,20))
        ax.set_title(title,fontsize=11,pad=12);ax.grid(axis="x",alpha=.17)
        ax.spines[["right","top","left"]].set_visible(False)
        ax.tick_params(axis="y",length=0);ax.set_xlabel("原序答案错误率（%）")
    axes[0].invert_yaxis()
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",bbox_to_anchor=(.55,.01),ncol=2,frameon=False)
    fig.suptitle("正确选项始终在场：呈现发生变化后，哪些原答更容易出错？",fontsize=16,y=.96)
    fig.subplots_adjust(left=.18,right=.98,bottom=.22,top=.79,wspace=.16)
    fig.savefig(BASE/"original_risk_by_probe.png",dpi=160,bbox_inches="tight",facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    main()
