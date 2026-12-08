"""Plot conditional alternative-answer gains and counts of corrections on the same items."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


STUDY = Path(__file__).resolve().parents[1]/"results/kev4b_aqua_depth_20261202"


def main():
    panel = json.loads((STUDY/"stats/summary.json").read_bytes())["all"]
    arms = ("R","D1","D2","D3")
    labels = ("完整换序","单删","双删","删至二选")
    y = np.arange(len(arms))
    alt = [panel["contrasts"][f"{a}-P"]["alternative_bits_per_original_error"] for a in arms]
    changes = [panel["contrasts"][f"{a}-raw"] for a in arms]
    plt.rcParams.update({"font.family":"Microsoft YaHei","font.size":11,"axes.unicode_minus":False})
    fig, (left,right) = plt.subplots(1,2,figsize=(10,4.3),sharey=True)
    fig.subplots_adjust(left=.12,right=.96,top=.81,bottom=.26,wspace=.24)
    left.set_title("原答错误时，找到正确替代项的收益",loc="left",pad=15,fontsize=12)
    for i,d in enumerate(alt):
        low,high = d["ci95"]
        left.hlines(i,low,high,color="#186f73",lw=2)
        left.scatter(d["mean"],i,s=37,color="#186f73",zorder=4)
        left.annotate(f"{d['mean']:.3f}",(d['mean'],i),xytext=(0,8),textcoords="offset points",ha="center",fontsize=9)
    left.set_xlim(0,.105)
    left.set_xlabel("bit / 原答错题")
    right.set_title("相对原始五选的实际换答结果",loc="left",pad=15,fontsize=12)
    for field,h,dy,color in (("rescued","纠正",-.17,"#186f73"),("harmed","改错",.17,"#bf7143")):
        count = [d[field]["count"] for d in changes]
        right.barh(y+dy,count,height=.28,label=h,color=color)
        for row,n in enumerate(count):
            right.text(n+1,row+dy,str(n),va="center",fontsize=9)
    right.legend(loc="lower center",bbox_to_anchor=(.5,-.46),ncol=2,frameon=False)
    right.set_xlabel("题数")
    right.set_xlim(0,94)
    left.set_yticks(y,labels)
    left.set_ylim(3.52,-.52)
    for ax in (left,right):
        ax.tick_params(length=0)
        ax.grid(axis="x",color="#e0e5e5",lw=.7)
        ax.set_axisbelow(True)
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.text(.12,.05,"共 1,600 题，原答错 831 题。左图为相对校准原始概率的增益及逐项 95% 配对区间。",fontsize=9,color="#435058")
    fig.savefig(STUDY/"matched_depth.png",dpi=180,facecolor="white",bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
