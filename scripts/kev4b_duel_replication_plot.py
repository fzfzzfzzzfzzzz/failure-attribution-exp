"""Plot accuracy at matched strict-win counts on the two complementary opponent sets."""
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np


OUT = Path(__file__).resolve().parents[1] / "results/kev4b_duel_replication_20261202"


def main():
    path = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/msyh.ttc"
    if path.exists():
        font_manager.fontManager.addfont(str(path))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(path)).get_name()
    fig, axes = plt.subplots(2, 2, figsize=(10.3, 6.9), sharey=True, sharex=True)
    colors = {"A": "#21679C", "B": "#C0602C"}
    for row, (part, dataset) in enumerate((("natural", "AQuA 数学  ·  1,280 题"),
                                            ("matched", "选项匹配数学  ·  480 题"))):
        summary = json.loads((OUT / f"scoring/{part}_summary.json").read_bytes())
        cells = summary["all"]["candidate_diagnostics"]["gradient"]
        for col, (subset, group) in enumerate((("all", "全部候选"), ("rank2", "只看原第二名"))):
            ax = axes[row, col]
            for key, name, shift in (("A", "原对手组", -.045), ("B", "换一组对手", .045)):
                stats = [cells[subset][key][str(k)]["rate"] for k in range(3)]
                rates = 100 * np.array([s["value"] for s in stats])
                lo, hi = 100 * np.array([s["ci95"] for s in stats]).T
                ax.errorbar(np.arange(3)+shift, rates, yerr=[rates-lo, hi-rates],
                            marker="o" if key=="A" else "s", linestyle="-" if key=="A" else "--",
                            color=colors[key], linewidth=1.55, ms=5.2, capsize=3, label=name)
            ax.set_title(f"{dataset}    |    {group}", fontsize=11, loc="left", pad=8)
            ax.set(xlim=(-.24, 2.24), ylim=(-1, 100), xticks=[0, 1, 2], yticks=range(0,101,20))
            ax.tick_params(length=0, pad=5)
            ax.spines[["right", "top", "left"]].set_visible(False)
            ax.spines["bottom"].set_color("#CDD5DA")
            ax.grid(axis="y", alpha=.18)
            if col == 0:
                ax.set_ylabel("候选实际正确率（%）", fontsize=10)
            if row == 1:
                ax.set_xlabel("在两种顺序下都击败的对手数", fontsize=10)
    handles, labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(.97,.951),
               frameon=False, ncol=2, fontsize=10)
    fig.suptitle("更换对手后，每多赢一场意味着什么？", x=.083, y=.95, ha="left", fontsize=16)
    fig.text(.084, .026, "误差线为按题配对重采样的 95% 区间。匹配数学保留共用同一组选项的完整五题组。",
             fontsize=9, color="#49545B")
    fig.subplots_adjust(left=.09, right=.97, top=.82, bottom=.14, wspace=.14, hspace=.42)
    fig.savefig(OUT / "win_gradient.png", dpi=175, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
