"""Plot actual development transitions and end-to-end latency for the three frozen reader paths."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

ROOT = Path(__file__).resolve().parents[1] / "results/system_one_candidate_reader_20261203"


def main():
    with (ROOT/"analysis/paired.csv").open(encoding="utf-8",newline="") as f:
        pairs={r["left"]:r for r in csv.DictReader(f) if r["seed"]=="within_item_seed_mean"
               and r["right"]=="native" and r["panel"]=="primary" and r["scope"]=="all"}
    cost=json.loads((ROOT/"online/cost.json").read_bytes())
    cost={r["path"]:r for r in cost if r["panel"]=="primary" and r["dataset"]=="ALL" and r["batch"]==1}
    fig,axes=plt.subplots(1,2,figsize=(9.0,4.0),layout="constrained")
    x=[0,1]
    for shift,field,label,color in [(-.18,"mean_n_fix","Corrected","#116b70"),(.18,"mean_n_harm","Newly wrong","#b0522e")]:
        vals=[float(pairs[method][field]) for method in ("decision","candidate")]
        bars=axes[0].bar([i+shift for i in x],vals,.34,label=label,color=color)
        axes[0].bar_label(bars,labels=[f"{v:.1f}" for v in vals],padding=3)
    axes[0].set(xticks=x,xticklabels=["Decision query","Candidate queries"],title="Changes relative to native KEV",
                ylabel="Questions (three-seed mean)")
    axes[0].set_ylim(0,max(3,axes[0].get_ylim()[1]*1.25))
    axes[0].legend(loc="upper right",fontsize=8,frameon=False)
    for shift,field,label,color in [(-.18,"p50_ms","P50","#456579"),(.18,"p95_ms","P95","#969fbb")]:
        vals=[cost[m][field] for m in ("native","shared","candidate")]
        bars=axes[1].bar([i+shift for i in (0,1,2)],vals,.34,label=label,color=color)
        axes[1].bar_label(bars,labels=[f"{v:.0f}" for v in vals],padding=3,fontsize=9)
    axes[1].set(xticks=[0,1,2],xticklabels=["Native","Decision","Candidate"],title="End-to-end singleton latency",
                ylabel="Milliseconds on RTX 3090")
    axes[1].set_ylim(0,axes[1].get_ylim()[1]*1.20)
    axes[1].legend(loc="upper right",fontsize=8,frameon=False)
    for ax in axes:
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.15)
        ax.set_axisbelow(True)
    out=ROOT/"figures";out.mkdir(exist_ok=True)
    fig.savefig(out/"dev_transitions_and_latency.png",dpi=175)
    plt.close(fig)


if __name__=="__main__":
    main()
