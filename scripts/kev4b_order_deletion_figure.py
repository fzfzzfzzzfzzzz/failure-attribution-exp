"""Paired bit gains and their uncertainty for the four main evaluation cohorts."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from kev4b_order_deletion_bits import OUT


def render():
    data = json.loads((OUT/"metrics.json").read_bytes())
    names = ("只加换序","只加删项","两者都加","换序后再加删项","删项后再加换序")
    contrasts = ("R/P","D/P","RD/P","D_after_R","R_after_D")
    colors = ("#225b88","#00806c","#1c2632","#6d837f","#6d837f")
    plt.rcParams.update({"font.family":"Microsoft YaHei","axes.unicode_minus":False,"font.size":10})
    fig, axes = plt.subplots(2,2,figsize=(9.2,5.8),sharex=True,sharey=True,layout="constrained")
    for i,design in enumerate(("single","pair")):
        for j,dataset in enumerate(("AQuA-RAT","CommonsenseQA")):
            panel = data[design][dataset]
            ax = axes[i,j]
            kind = "逐一单删" if design=="single" else "删至二选"
            ax.set_title(f"{dataset}  ·  {kind}  ·  {panel['n']} 题",loc="left",fontsize=11)
            ax.axvline(0,color="#66707a",lw=1)
            for k,(contrast,clr) in enumerate(zip(contrasts,colors,strict=True)):
                gain = panel["contrasts"][contrast]["total"]
                lo,hi = gain["ci95"]
                ax.hlines(k,lo,hi,color=clr,lw=1.6)
                ax.scatter(gain["mean"],k,color=clr,s=34,zorder=3)
            ax.axhline(2.5,color="#c7cbcd",lw=.7)
            ax.set_yticks(range(len(names)),names)
            ax.set_ylim(4.55,-.55)
            ax.set_xticks(np.arange(-.05,.21,.05))
            ax.grid(axis="x",color="#e2e5e7",lw=.65)
            ax.set_axisbelow(True)
            ax.tick_params(length=0)
            for side in ax.spines.values():
                side.set_visible(False)
    fig.supxlabel("测试集平均对数评分增益（bit/题，点为均值，线为 95% 配对区间）",fontsize=11)
    fig.savefig(OUT/"gains.png",dpi=180,facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    render()
