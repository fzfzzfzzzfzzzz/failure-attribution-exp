"""Compare all three paired accuracy differences across the two official data sources."""
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np

from kev4b_csqa_duel_score import OUT, PARTS, STUDY


def main():
    font=Path(os.environ.get("WINDIR","C:/Windows"))/"Fonts/msyh.ttc"
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"]=font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams["axes.unicode_minus"]=False
    rows=[json.loads((OUT/f"{p}_summary.json").read_bytes())["all"] for p in PARTS]
    keys=["wins vs original","margin vs original","margin vs wins"]
    names=["双序胜数 减 原始五选","连续分差 减 原始五选","连续分差 减 双序胜数"]
    source=["官方开发集","官方训练集留作评估"]
    colors=["#276494","#B55232"]
    bound=max(abs(z)*100 for r in rows for k in keys for z in r["contrasts"][k]["ci95"])
    lim=max(2,int(np.ceil(bound+0.3)))
    fig,axes=plt.subplots(1,2,figsize=(10.0,3.7),sharey=True)
    for ax,r,title,color in zip(axes,rows,source,colors):
        ax.axvline(0,color="#8699A6",ls="--",lw=1)
        for j,key in enumerate(keys):
            d=r["contrasts"][key]
            point=d["delta"]*100
            low,high=np.array(d["ci95"])*100
            ax.errorbar(point,2-j,xerr=[[max(0,point-low)],[max(0,high-point)]],
                        marker="o",color=color,capsize=4,ms=6,lw=1.8)
        ax.set(yticks=[2,1,0],yticklabels=names,ylim=(-.55,2.55),xlim=(-lim,lim))
        ax.set_title(f"{title}   ·   {r['n']:,} 题",loc="left",fontsize=11,pad=9)
        ax.set_xlabel("选对率之差（百分点）",fontsize=10)
        ax.grid(axis="x",alpha=.13)
        ax.spines[["top","left","right"]].set_visible(False)
        ax.spines["bottom"].set_color("#BEC6CD")
        ax.tick_params(axis="both",length=0,pad=5)
    fig.suptitle("同一批常识题，换一种选答规则能多答对多少？",x=.065,y=.96,ha="left",fontsize=15)
    fig.text(.066,.035,"点为准确率差，横线为按题配对的 95% 区间。正值表示前一种规则答对更多题。",fontsize=9,color="#4D5862")
    fig.subplots_adjust(left=.20,right=.975,bottom=.23,top=.75,wspace=.16)
    fig.savefig(STUDY/"paired_accuracy.png",dpi=170,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    main()
