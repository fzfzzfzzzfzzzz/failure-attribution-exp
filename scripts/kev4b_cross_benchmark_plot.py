"""Plot prespecified paired accuracy contrasts with question- or article-level intervals."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "results/kev4b_cross_benchmark_20261202"


def main():
    metrics = json.loads((STUDY/"scoring/metrics.json").read_bytes())
    plt.rcParams.update({"font.family":"Microsoft YaHei", "axes.unicode_minus":False, "font.size":11})
    fig, axes = plt.subplots(1,2,figsize=(10.4,3.8),sharex=True,sharey=True)
    colors = ["#176b72","#28538c","#9e521b"]
    labels = ["双序胜数","连续分差","低于 80% 用胜数"]
    for ax,part,title in zip(axes,("arc","race"),("ARC-Challenge · 科学","RACE-high · 阅读理解")):
        vals = metrics[part]["contrasts"]
        ax.axvline(0,color="#56626b",lw=.9)
        for iy,(name,clr) in enumerate(zip(("wins","margin","wins_low80"),colors)):
            res = vals[f"{name} vs original"]
            value = res["delta"]*100
            low,high = [x*100 for x in res["ci95"]]
            ax.hlines(iy,low,high,color=clr,lw=2.5)
            ax.vlines([low,high],iy-.06,iy+.06,color=clr,lw=1)
            ax.scatter(value,iy,color=clr,s=46,zorder=3)
            ax.annotate(f"{value:+.2f}",(value,iy),xytext=(0,9),textcoords="offset points",
                        ha="center",color=clr,fontsize=10)
        ax.set_title(title,loc="left",fontweight="bold",fontsize=13,pad=10)
        ax.set_yticks(range(3),labels)
        ax.set_ylim(2.45,-.5)
        ax.tick_params(axis="both",length=0)
        ax.grid(axis="x",color="#dfe3e5",lw=.65)
        ax.set_axisbelow(True)
        for side in ax.spines.values():
            side.set_visible(False)
    fig.subplots_adjust(left=.15,right=.97,bottom=.29,top=.83,wspace=.16)
    fig.text(.55,.13,"相对原始四选的准确率变化（百分点）",ha="center")
    fig.text(.15,.035,"每组 600 题。线段为配对 95% 区间，科学题按题重采样，阅读题按文章重采样。",fontsize=9,color="#46525a")
    fig.savefig(STUDY/"paired_accuracy.png",dpi=180,bbox_inches="tight",facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
