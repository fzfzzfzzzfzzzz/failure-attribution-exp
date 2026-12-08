"""Accuracy by program depth from the three frozen developer-set readouts."""
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1] / "results/system_one_parent_20261203"


def rows(path):
    return (json.loads(s) for s in path.read_bytes().splitlines())


def collect():
    depth_scores = defaultdict(list)
    labels = {r["qid"]: r for r in rows(ROOT / "metadata/labels/dev.jsonl")}
    for arm in ("answer", "fixed", "parent"):
        for seed in (101, 211, 307):
            by_depth = defaultdict(list)
            source = ROOT / "run/predictions/dev" / f"{arm}_s{seed}.jsonl"
            for r in rows(source):
                y = labels[r["qid"]]
                predicted = r["parent_probability"]
                digit = max(range(10), key=predicted.__getitem__)
                answer = r["conditions"]["own"]["prediction"] in y["gold"]
                native = r["order"][r["native_logits"].index(max(r["native_logits"]))] in y["gold"]
                by_depth[y["depth"]].append((digit == y["parent_value"], answer, native))
            for depth, outcomes in by_depth.items():
                assert len(outcomes) == 32
                for metric, values in zip(("parent", "final", "native"), zip(*outcomes), strict=True):
                    depth_scores[arm, metric, depth].append(100 * sum(values)/len(values))
    return depth_scores


def plot():
    data = collect()
    fig, axs = plt.subplots(1, 2, figsize=(9.4, 4.4), sharey=True, layout="constrained")
    depths = [1, 2, 4, 8]
    styles = [("answer", "Answer only", "#636b73", "o", -.12),
              ("fixed", "Fixed steps", "#157a81", "s", 0),
              ("parent", "Final-step parent", "#ae4d13", "D", .12)]
    for ax, metric, title in zip(axs, ("parent", "final"), ("A   Parent digit", "B   Final answer"), strict=True):
        for arm, label, color, marker, offset in styles:
            xs = [i + offset for i in range(4)]
            values = [data[arm, metric, d] for d in depths]
            means = [sum(v)/len(v) for v in values]
            ax.plot(xs, means, marker=marker, color=color, label=label, lw=1.5, ms=5)
            ax.vlines(xs, [min(v) for v in values], [max(v) for v in values], color=color, lw=1.2)
        if metric == "final":
            ax.plot(range(4), [data["answer", "native", d][0] for d in depths],
                    "x--", color="#181b1f", lw=1., label="Native KEV")
        ax.set(title=title, xticks=range(4), xticklabels=depths, ylim=(-2, 104), xlabel="Dependency depth")
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.grid(axis="y", alpha=.20)
        ax.spines[["top", "right"]].set_visible(False)
    axs[0].set_ylabel("Development accuracy")
    handles, names = axs[1].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncols=4, frameon=False, fontsize=9)
    out = ROOT / "figures"
    out.mkdir(exist_ok=True)
    fig.savefig(out / "dev_accuracy_by_depth.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    plot()
