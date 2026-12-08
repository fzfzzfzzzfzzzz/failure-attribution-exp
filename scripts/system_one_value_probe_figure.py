"""Plot the principal frozen readout and shuffled-label control from per-endpoint estimates."""
from argparse import ArgumentParser
from collections import defaultdict
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import numpy as np

from system_one_fact_following_freeze import lines


ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/"results/system_one_value_probe_20261203"
NAMES={"downhill_speed":"下山速度","worker_days":"剩余工作量","first_interest":"首期利息",
       "undiscounted_cost":"原价折算金额","bananas_needed":"所需香蕉数","graduates_without_degree":"无研究生学位的大学毕业者",
       "machine_minutes":"机器运行时长","candy_offset":"糖果份额差"}
METHODS=("true","shuffle101","shuffle211","shuffle307")


def counts(predictions,metrics):
    sets=defaultdict(list)
    for r in lines(predictions):
        if r["representation"]=="last24" and r["modality"]==r["train_modality"] and r["split"]=="dev":
            sets[r["quantity"],r["modality"]].append(r)
    with metrics.open(encoding="utf-8-sig") as fp:
        table={(r["quantity"],r["eval_modality"],r["probe"]):float(r["hit"]) for r in csv.DictReader(fp)
               if r["split"]=="dev" and r["representation"]=="last24" and
               r["train_modality"]==r["eval_modality"] and r["template"]=="all"}
    values={}
    for (family,modality),group in sets.items():
        assert len(group)==24 and len({r["pair_id"] for r in group})==24
        support=np.array(sorted({r["value"] for r in group}))
        hit={}
        for model in METHODS:
            score=0
            for r in group:
                number=r["outputs"][model]["continuous"]
                decoded=support[np.abs(support-number).argmin()]
                assert decoded==r["outputs"][model]["decoded"]
                score+=int(decoded==r["value"])
            assert np.isclose(score/24,table[family,modality,model])
            hit[model]=score
        values[family,modality]=(hit["true"],sum(hit[c] for c in METHODS[1:])/3)
    assert len(values)==16
    return values


def plot(values,destination):
    font=Path("C:/Windows/Fonts/msyh.ttc")
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"]=font_manager.FontProperties(fname=font).get_name()
    else:
        plt.rcParams["font.family"]=["Noto Sans CJK SC","DejaVu Sans"]
    fig,axes=plt.subplots(1,2,figsize=(10.0,6.35),sharey=True)
    fig.subplots_adjust(left=.182,right=.97,bottom=.235,top=.805,wspace=.19)
    fig.text(.045,.94,"哪些中间量能从题干表示读出？",fontsize=18,weight="bold",color="#193544")
    fig.text(.045,.881,"两个未见模板，每种中间量 24 题。颜色标记为按最近合法值解码后的命中题数。",fontsize=10,color="#4c6370")
    fill="#167361"; control="#b15240"
    for ax,mod,title in zip(axes,("direct","derived"),("直接给出中间值","从条件推导中间值"),strict=True):
        for j,fam in enumerate(NAMES):
            y=len(NAMES)-1-j
            score,shuf=values[fam,mod]
            ax.hlines(y,min(score,shuf),max(score,shuf),color="#bccdca",linewidth=2.3,zorder=2)
            ax.scatter(shuf,y,marker="D",s=34,facecolors="white",edgecolors=control,linewidth=1.3,zorder=4)
            ax.scatter(score,y,marker="o",s=68,color=fill,zorder=3)
            ax.annotate(str(score),(score,y),xytext=(0,7),textcoords="offset points",ha="center",color=fill,fontsize=9)
            ax.annotate(f"{shuf:.1f}",(shuf,y),xytext=(0,-11),textcoords="offset points",ha="center",color=control,fontsize=8)
        ax.axvline(4,ls="--",lw=.9,color="#85959a",zorder=1)
        ax.set_xlim(-1.2,25.4)
        ax.set_ylim(-.6,7.7)
        ax.set_xticks([0,4,8,12,16,20,24])
        ax.tick_params(axis="both",length=0,labelsize=9,pad=5)
        ax.yaxis.grid(True,color="#eff3f3");ax.set_axisbelow(True)
        ax.set_yticks(range(8),list(reversed(NAMES.values())),fontsize=10)
        ax.set_title(title,fontsize=13,weight="bold",color="#244751",pad=10)
        ax.set_xlabel("命中题数 / 24",fontsize=9,color="#4c6370")
        for side in ("top","right","left"):ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#cbd4d7")
    fig.legend(handles=[Line2D([],[],marker="o",color=fill,lw=0,label="真实标签"),
                        Line2D([],[],marker="D",markerfacecolor="white",markeredgecolor=control,color=control,lw=0,label="打乱标签（三次平均）"),
                        Line2D([],[],color="#85959a",ls="--",lw=1,label="随机猜测六个值的期望（4 题）")],
               loc="lower center",bbox_to_anchor=(.5,.097),frameon=False,ncol=3,fontsize=9)
    fig.text(.045,.052,"使用第 24 层最后一个题干 token。训练与评估的输入形式相同，命中数衡量区分六个已知数值的能力。",fontsize=9,color="#4c6370")
    destination.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(destination,dpi=170,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--predictions",type=Path,default=RUN/"analysis/predictions.jsonl")
    parser.add_argument("--metrics",type=Path,default=RUN/"analysis/metrics.csv")
    parser.add_argument("--out",type=Path,default=RUN/"figures/value_decoding_by_quantity.png")
    opt=parser.parse_args()
    data=counts(opt.predictions,opt.metrics)
    plot(data,opt.out)
    print(data)
