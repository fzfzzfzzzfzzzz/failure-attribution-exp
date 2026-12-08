"""Per-question direction following and exact answer switching on the primary explicit panel."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import ListedColormap
import numpy as np

from system_one_fact_following_freeze import OUT


NAMES = {"43025":"茶杯组合数","69984":"下山速度","44564":"剩余工作量","78574":"糖果份额差",
         "3540":"首期利息","56800":"原价折算金额","62887":"所需香蕉总数","38820":"无研究生学位人数",
         "36239":"机器运转时长","35136":"百位可选数字数","62798":"既约分数的分子","76638":"展开式的系数"}


def main():
    src = OUT/"analysis/cases.csv"
    with src.open(encoding="utf-8-sig") as handle:
        rows = [r for r in csv.DictReader(handle) if r["family"]=="explicit_intermediate" and r["panel"]=="primary"]
    assert len(rows) == len(NAMES)
    font = Path("C:/Windows/Fonts/msyh.ttc")
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=font).get_name()
    else:
        plt.rcParams["font.family"] = ["Noto Sans CJK SC", "DejaVu Sans"]
    fig, axes = plt.subplots(1,2,figsize=(9.0,6.9), sharey=True)
    fig.subplots_adjust(left=.245, right=.965, top=.825, bottom=.12, wspace=.16)
    fig.text(.04,.95,"替换一条中间事实后，哪些题跟着改变？",fontsize=17,weight="bold",color="#19323e")
    fig.text(.04,.901,"主开发集 12 题  ·  格内数字为满足条件的种子数 / 评估种子数",fontsize=10,color="#385264")
    palette = ListedColormap(["#eff3f3","#c7e4df","#72bfae","#197b6b"])
    xlabels = ["原生","决策读取","候选读取"]
    for ax, field, title in zip(axes, ("joint_logp","correct_switch"),
                                ("新正确项概率升、旧正确项概率降","原题与改题均选对"), strict=True):
        counts = np.array([[int(d[f"{m}_{field}_seeds"]) for m in ("native","decision","candidate")] for d in rows])
        den = np.array([1,3,3])
        colors = np.rint(counts / den * 3)
        ax.imshow(colors,cmap=palette,vmin=0,vmax=3,aspect="auto",interpolation="nearest")
        ax.set_xticks(range(3),xlabels,fontsize=10)
        ax.set_title(title,fontsize=11,pad=10)
        for i,row in enumerate(counts):
            for j,k in enumerate(row):
                ax.text(j,i,f"{k}/{den[j]}",ha="center",va="center",fontsize=9.5,
                        color="white" if colors[i,j]>=3 else "#173f40")
        ax.set_xticks(np.arange(-.5,3),minor=True)
        ax.set_yticks(np.arange(-.5,len(rows)),minor=True)
        ax.grid(which="minor",color="white",linewidth=1.5)
        ax.tick_params(which="both",length=0, pad=7)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0].set_yticks(range(len(rows)),[f"{NAMES[r['qid'].split(':')[-1]]}   {r['original_fact']} → {r['replacement_fact']}" for r in rows],fontsize=9.1)
    fig.text(.04,.038,"原生 KEV 的输出固定。两个学习读出分别使用三个预先固定的训练种子。",fontsize=9,color="#385264")
    dest=OUT/"figures/explicit_primary_questions.png"
    dest.parent.mkdir(exist_ok=True)
    fig.savefig(dest,dpi=165,facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
