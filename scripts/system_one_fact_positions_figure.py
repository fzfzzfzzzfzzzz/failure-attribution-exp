"""Draw and cross-check primary-panel fact-following counts for every source question."""
import csv
from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import ListedColormap
import numpy as np

from system_one_fact_following_figure import NAMES
from system_one_fact_following_freeze import ROOT, lines, write


RUN = ROOT / "results/system_one_fact_positions_20261203"
METHODS = ("decision", "candidate")
STRATEGIES = ("equal", "fact", "near")


def count_observations():
    pairs = [p for p in lines(RUN/"design/pairs.jsonl") if p["panel"]=="primary"]
    assert len(pairs) == len(NAMES) == 12
    observed = {}
    for r in lines(RUN/"scores/scored.jsonl"):
        if r["panel"]!="primary" or r["method"] not in METHODS or r["anchor"]=="natural":
            continue
        key = (r["qid"], r["method"], r["strategy"], r["seed"], r["anchor"])
        candidates = {c["id"]:c for c in r["candidates"]}
        up,down = r["gold_edited"], r["gold_original"]
        success = (candidates[up]["edited_logp"] > candidates[up]["original_logp"] and
                   candidates[down]["edited_logp"] < candidates[down]["original_logp"])
        assert success == r["joint_logp"] and key not in observed
        observed[key] = success
    assert len(observed) == 12*2*3*3*2
    counts = {}
    for p in pairs:
        for method in METHODS:
            for strategy in STRATEGIES:
                key = (p["qid"], method, strategy)
                counts[key] = sum(all(observed[*key,seed,anchor] for anchor in ("original","edited"))
                                  for seed in (101,211,307))
    with (RUN/"analysis/all_seeds_by_question.csv").open(encoding="utf-8-sig") as handle:
        official = {(r["base_id"],r["method"],r["strategy"]):int(r["successes"]) for r in csv.DictReader(handle)
                    if r["scope"]=="primary" and r["anchor"]=="both" and r["metric"]=="joint_logp" and r["method"] in METHODS}
    assert counts == official
    return pairs, counts


def main():
    pairs, counts = count_observations()
    font = Path("C:/Windows/Fonts/msyh.ttc")
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=font).get_name()
    else:
        plt.rcParams["font.family"] = ["Noto Sans CJK SC", "DejaVu Sans"]
    fig, axes = plt.subplots(1,2,figsize=(9.2,7.0),sharey=True)
    fig.subplots_adjust(left=.254,right=.964,top=.811,bottom=.132,wspace=.105)
    fig.text(.032,.949,"只改变证据位置后，哪些题能跟随事实？",fontsize=17.5,weight="bold",color="#163743")
    fig.text(.032,.901,"主开发集 12 题　·　格内为两种固定条件均命中的训练种子数 / 3",fontsize=10.4,color="#3b5361")
    colors = ListedColormap(["#f1f4f5","#c3e2dc","#72bdaa","#15796b"])
    for ax, method, title in zip(axes,METHODS,("决策位置读取","候选分别读取"),strict=True):
        matrix = np.array([[counts[p["qid"],method,s] for s in STRATEGIES] for p in pairs])
        ax.imshow(matrix,cmap=colors,vmin=0,vmax=3,aspect="auto",interpolation="nearest")
        ax.set_title(title,fontsize=12,pad=9,color="#193640")
        ax.set_xticks(range(3),["等距取样","对准事实","邻近词末"],fontsize=9.6)
        ax.set_xticks(np.arange(-.5,3),minor=True)
        ax.set_yticks(np.arange(-.5,len(pairs)),minor=True)
        ax.grid(which="minor",color="white",linewidth=1.3)
        ax.tick_params(which="both",length=0,pad=7)
        for i,row in enumerate(matrix):
            for j,t in enumerate(row):
                ax.text(j,i,f"{t}/3",ha="center",va="center",fontsize=10,color="white" if t==3 else "#103d40")
        for spine in ax.spines.values():
            spine.set_visible(False)
    labels=[f"{NAMES[r['qid'].split(':')[-1]]}   {r['original_fact']} → {r['replacement_fact']}" for r in pairs]
    axes[0].set_yticks(range(len(pairs)), labels,fontsize=9)
    fig.text(.032,.062,"分别固定原题和改题的原生分数及查询表示，仅将读出可见的证据从原题换成改题。",fontsize=9,color="#3b5361")
    fig.text(.032,.033,"每次均须使新正确项的归一化概率上升，同时使旧正确项的概率下降。",fontsize=9,color="#3b5361")
    stream = BytesIO()
    fig.savefig(stream,format="png",dpi=170,facecolor="white")
    plt.close(fig)
    write(RUN/"figures/primary_question_stability.png", stream.getvalue())
    print("Verified 72 question-method-position cells from candidate log probabilities and paired case table.")


if __name__ == "__main__":
    main()
