"""Plot the original runner-up's gold rate and the size of every win-count bin."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np


BASE = Path(__file__).resolve().parents[1] / "results/kev4b_complement_20261202/stability"
PANELS = [
    ("AQuA-RAT", "main", "AQuA 数学主样本"),
    ("CommonsenseQA", "main", "CommonsenseQA 常识主样本"),
    ("AQuA-RAT", "external", "AQuA 官方 test"),
]
STYLES = {
    "A": ("#176b87", "o", "原对手组"),
    "B": ("#c1672c", "s", "新对手组"),
    "full": ("#593d89", "D", "四位对手"),
}


def wilson(k, n):
    z = 1.959963984540054
    p = k / n
    scale = 1 + z*z/n
    middle = (p + z*z/(2*n)) / scale
    radius = z * np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / scale
    return max(0, middle-radius), min(1, middle+radius)


def plot(summary, output):
    plt.rcParams.update({
        "font.family": ["Microsoft YaHei", "DejaVu Sans"], "axes.unicode_minus": False,
        "font.size": 10, "axes.labelcolor": "#29303a", "text.color": "#29303a",
        "xtick.color": "#4d5561", "ytick.color": "#4d5561",
    })
    fig = plt.figure(figsize=(14.3, 8.35), facecolor="white")
    fig.text(.068, .965, "原第二名的双序对决胜数与正确率", fontsize=22, weight="bold", va="top")
    fig.text(.069, .906, "同一选项在两个顺序中都击败对手，记一胜。每格下方列出正确数 / 该档候选数。", fontsize=11)
    legend = [Line2D([0], [0], color=color, marker=marker, markersize=6, linewidth=1.4, label=label)
              for color, marker, label in STYLES.values()]
    fig.legend(handles=legend, loc="upper right", bbox_to_anchor=(.97, .971),
               ncol=3, columnspacing=1.2, frameon=False, handlelength=1.5)
    grid = fig.add_gridspec(2, 3, top=.822, bottom=.096, left=.076, right=.975, hspace=.34, wspace=.13)
    for col, (dataset, panel, label) in enumerate(PANELS):
        sample = summary["panels"][dataset][panel]
        counts = sample["candidate_tables"]["2"]
        for row, methods in enumerate((("A", "B"), ("full",))):
            sub = grid[row, col].subgridspec(2, 1, height_ratios=[5.3, 1.17], hspace=.17)
            ax = fig.add_subplot(sub[0])
            tally = fig.add_subplot(sub[1])
            last = 2 if row == 0 else 4
            locations = list(range(last + 1))
            ax.set_xlim(-.33, last+.33)
            ax.set_ylim(-.035, 1.035)
            ax.set_yticks(np.arange(0, 1.01, .25))
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.set_xticks(locations, [f"{i} 胜" for i in locations])
            ax.tick_params(axis="both", length=0, labelsize=9)
            ax.tick_params(axis="y", labelleft=col == 0)
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.grid(axis="y", color="#dfe3e8", linewidth=.7)
            ax.set_axisbelow(True)
            if col == 0:
                ax.set_ylabel("原第二名为正确答案的比例", fontsize=10)
            if row == 0:
                ax.set_title(f"{label}（{sample['n']} 题）", loc="left", fontsize=12, weight="bold", pad=9)
            tally.set_xlim(ax.get_xlim())
            tally.set_ylim(-.5, 1.5)
            tally.axis("off")
            for idx, name in enumerate(methods):
                color, marker, _ = STYLES[name]
                offset = (-.09 if idx == 0 else .09) if len(methods) > 1 else 0
                points = []
                for k in locations:
                    v = counts[name][str(k)]
                    n, hit = v["candidates"], v["correct"]
                    text = f"{hit}/{n}" if n else "—"
                    y = 1.06 - idx*.91 if row == 0 else .77
                    tally.text(k, y, text, color=color, ha="center", va="center", fontsize=9, weight="medium")
                    if not n:
                        points.append(np.nan)
                        continue
                    val = hit / n
                    low, high = wilson(hit, n)
                    points.append(val)
                    ax.errorbar(k+offset, val, yerr=[[max(0,val-low)], [max(0,high-val)]],
                                ecolor=color, elinewidth=1.45, capsize=3, linestyle="none", alpha=.86)
                ax.plot(np.array(locations)+offset, points, color=color, marker=marker,
                        lw=1.05, markersize=6.8, markeredgecolor="white", markeredgewidth=.7)
    fig.text(.069, .048, "上排为两组各两位对手的结果。下排覆盖全部四位对手。竖线为分箱命中率的 Wilson 95% 区间，空档以短线标示。",
             fontsize=10, color="#4d5561")
    fig.savefig(output, dpi=155, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot(json.loads((BASE / "summary.json").read_bytes()), BASE / "opponent_wins_rank2.png")
