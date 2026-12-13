"""Plot two Hybrid margin reversals from the archived native KEV-4B logits."""

import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FixedLocator


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "results/hybrid_pruning_20261211/hybrid"
CASES = ((48, "图形面积", "s0007", "s0004", "#9B482C"),
         (61, "运行代码", "s0006", "s0010", "#116870"))


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return list(map(json.loads, stream))


def margins(qid, gold, rival, menus, predictions):
    full, short = menus[qid]["original_order"], menus[qid]["order"]
    assert gold in short and rival in short and 2 < len(short) < len(full)
    values = []
    for order in (full, short):
        row = predictions[qid, tuple(order)]
        scores = dict(zip(order, row["logits"], strict=True))
        assert row["prediction"] == max(order, key=scores.get)
        assert max(short, key=scores.get) in {gold, rival}
        values.append(scores[gold] - scores[rival])
    assert values[0] * values[1] < 0
    return values, short


def main():
    names = {f.name for f in font_manager.fontManager.ttflist}
    families = ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC", "SimHei", "PingFang SC")
    font = next((f for f in families if f in names), None)
    if font is None:
        raise RuntimeError("Install a simplified Chinese font such as Noto Sans CJK SC.")
    mpl.rcParams.update({"font.family": font, "font.size": 10, "axes.unicode_minus": False})
    panels = {r["qid"]: r for r in read_rows(SOURCE/"panels.jsonl") if r["arm"] == "hybrid"}
    predictions = {(r["qid"], tuple(r["order"])): r for r in read_rows(SOURCE/"kev4/predictions.jsonl")}
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.82), sharey=True, facecolor="white")
    fig.subplots_adjust(left=.095, right=.97, top=.75, bottom=.26, wspace=.20)
    fig.text(.035, .96, "标注步骤与另一候选的分差", size=15, weight="bold", va="top", color="#222B31")
    fig.text(.035, .865, "Δ = 标注步骤分数 − 另一候选分数（logit）", size=9.5, color="#414B51")
    for ax, (idx, task, gold, rival, color) in zip(axes, CASES, strict=True):
        qid = f"ww-algorithm_generated-{idx:04d}"
        (b, c), short = margins(qid, gold, rival, panels, predictions)
        print(f"{qid}: B {b:+.9f}, C {c:+.9f}")
        ax.set_title(f"AG-{idx:04d}  {task}　｜　第 {int(gold[1:])} 步 − 第 {int(rival[1:])} 步",
                     loc="left", fontsize=10.5, fontweight="bold", pad=8, color="#222B31")
        ax.set(xlim=(-.27, 1.27), ylim=(-.34, .19))
        ax.yaxis.set_major_locator(FixedLocator([-.3, -.2, -.1, 0, .1]))
        ax.grid(axis="y", linestyle=":", color="#D7DCDF", linewidth=.7)
        ax.axhline(0, lw=1.3, color="#48535A")
        ax.plot([0, 1], [b, c], color=color, lw=2)
        ax.annotate("", xy=(.60, b+.60*(c-b)), xytext=(.43, b+.43*(c-b)),
                    arrowprops=dict(arrowstyle="-|>", color=color, mutation_scale=13, lw=1.6))
        for x, value in enumerate((b, c)):
            ax.scatter(x, value, s=52, facecolor="white" if x == 0 else color, edgecolor=color, lw=1.8, zorder=3)
            offset = 7 if value > 0 else -8
            ax.annotate(f"{value:+.3f}", (x, value), xytext=(0, offset), textcoords="offset points",
                        ha="center", va="bottom" if value > 0 else "top", weight="bold", color=color)
        ax.set_xticks([0, 1], ["B  沿用全名单分数", "C  短名单重打分"], fontsize=9.2)
        ax.tick_params(axis="both", length=0, pad=5, colors="#37434B")
        ax.spines[:].set_visible(False)
        kept = "、".join(str(int(s[1:])) for s in short)
        ax.text(.5, -.29, f"短名单保留第 {kept} 步", transform=ax.transAxes,
                ha="center", va="top", size=9.3, color="#414B51")
    fig.savefig(HERE/"剪枝重判_案例分差.png", dpi=240, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
