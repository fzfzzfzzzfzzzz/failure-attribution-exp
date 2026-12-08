"""Paired development effects at the preregistered reading budget."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

ROOT = Path(__file__).resolve().parents[1] / "results/system_one_partial_prefix_20261203"


def position_plot(out):
    rows=[json.loads(s) for s in (ROOT/"position/analysis/scored.jsonl").read_bytes().splitlines()]
    fig, axes=plt.subplots(1,2,figsize=(9.0,3.9),layout="constrained")
    for ax,name,title,variants in [
        (axes[0],"real","48 real development questions",(("own","Own prefix"),("donor","Other question"))),
        (axes[1],"oracle","64 development programs",(("true_late","Correct parent value"),("wrong_late","Wrong parent value"))),
    ]:
        group=[r["arms"] for r in rows if r["panel"]==name]
        native=sum(a["native/none"]["correct"] for a in group)
        ax.axhline(native,color="#33383b",linestyle=":",label=f"No prefix ({native})",lw=1)
        for (arm,label),offset,color in zip(variants,[-.18,.18],["#146b79","#ac562c"],strict=True):
            ys=[sum(a[f"{site}/{arm}"]["correct"] for a in group) for site in ("pre_options","pre_decide")]
            bars=ax.bar([offset,1+offset],ys,width=.33,label=label,color=color)
            ax.bar_label(bars,padding=3)
        ax.set(xticks=[0,1],xticklabels=["Before options","Before decision"],ylim=(0,len(group)*1.08),
               ylabel="Questions correct",title=title)
        ax.spines[["top","right"]].set_visible(False)
        ax.legend(loc="upper right",frameon=False,fontsize=8)
    fig.savefig(out/"prefix_position.png",dpi=170)
    plt.close(fig)


def main():
    with (ROOT/"analysis/paired.csv").open(encoding="utf-8",newline="") as f:
        rows = {(r["panel"],r["comparator"],int(r["budget"])):r for r in csv.DictReader(f) if r["subset"]=="real"}
    panels = (("archived","Archived trajectories (20 real questions)"),
              ("blind","Teacher saw only the stem (48 questions)"))
    comparators = (("none","No prefix"),("donor","Matched other question"),("filler","Matched filler"))
    fig,axes=plt.subplots(1,2,figsize=(10,4),sharex=True,sharey=True,layout="constrained")
    for ax,(panel,title) in zip(axes,panels,strict=True):
        for j,(comp,label) in enumerate(comparators):
            for budget,offset,color,marker in [(32,.12,"#718692","s"),(96,-.12,"#963d14","o")]:
                row=rows[panel,comp,budget]
                d,lo,hi=[100*float(row[k]) for k in ("accuracy_delta","ci_low","ci_high")]
                ax.errorbar(d,2-j+offset,xerr=[[d-lo],[hi-d]],color=color,fmt=marker,capsize=3,
                            ms=5,label=f"Up to {budget} tokens" if j==0 else None)
        ax.axvline(0,color="#50565a",lw=.9)
        ax.set(yticks=[2,1,0],yticklabels=[c[1] for c in comparators],ylim=(-.55,2.55),title=title,
               xlim=(-1.5,7),xlabel="Accuracy difference (percentage points)")
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="x",alpha=.17)
    h,l=axes[1].get_legend_handles_labels()
    fig.legend(h,l,ncols=2,loc="outside lower center",frameon=False)
    out=ROOT/"figures"
    out.mkdir(exist_ok=True)
    fig.savefig(out/"paired_prefix_effects.png",dpi=170)
    plt.close(fig)
    position_plot(out)


if __name__=="__main__":
    main()
