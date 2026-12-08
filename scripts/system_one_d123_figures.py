"""Rebuild the stage figures from frozen D1-D3 scores and deployment timings."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter

ROOT = Path(__file__).resolve().parents[1] / "results/system_one_d123_20261202"
OUT = ROOT / "figures"
BLUE = "#155d80"
ORANGE = "#ad5117"
GRAY = "#545b63"


def measurements(folder):
    stats = json.loads((ROOT / folder / "summary.json").read_bytes())["stats"]
    return {s["method"]: s["avg_s"] for s in stats if s["subset"] == "ALL" and s["batch"] == 1}


def performance():
    with (ROOT / "analysis/seed_means.csv").open(newline="", encoding="utf-8") as stream:
        accuracy = {(r["part"], r["method"]): 100 * float(r["accuracy"])
                    for r in csv.DictReader(stream) if r["stage"] == "synth"}
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.7), layout="constrained")
    for part, style, tag in [("confirm", "-", "Confirmation"), ("ood", "--", "Held-out composition")]:
        for models, color, marker, objective in [
            (("M1", "M3", "M3k4"), BLUE, "o", "answer"),
            (("M2", "M4", "M4k4"), ORANGE, "s", "answer + state"),
        ]:
            axes[0].plot([1, 2, 4], [accuracy[part, m] for m in models], linestyle=style,
                         marker=marker, mfc="white" if style == "--" else color,
                         color=color, label=f"{tag}, {objective}")
    axes[0].set(xticks=[1, 2, 4], xlabel="Shared block iterations at train and test",
                ylabel="Accuracy (three-seed mean)", title="A   Increasing the iteration budget")
    axes[0].yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    axes[0].legend(loc="center right", fontsize=8, frameon=False)

    primary = measurements("deployment_benchmark")
    k4 = measurements("deployment_k4")
    for model, label, color, offset in [
        ("M0", "Native KEV", GRAY, (6, 5)),
        ("M1", "K=1, answer", BLUE, (-78, 12)),
        ("M4", "K=2, answer + state", ORANGE, (8, -12)),
        ("M4k4", "K=4, answer + state", ORANGE, (-106, 10)),
    ]:
        times = k4 if model == "M4k4" else primary
        overhead = 100 * (times[model] / times["M0"] - 1)
        point = (overhead, accuracy["confirm", model])
        axes[1].scatter(*point, color=color, s=52, zorder=3)
        axes[1].annotate(label, point, xytext=offset, textcoords="offset points", fontsize=9,
                         arrowprops=dict(arrowstyle="-", lw=.6, color=color))
    axes[1].set(xlabel="Extra mean end-to-end singleton latency vs. same-card M0",
                ylabel="Confirmation accuracy (three-seed mean)",
                title="B   Measured accuracy and deployment cost",
                xlim=(-.08, .99), ylim=(37.25, 39.05))
    axes[1].xaxis.set_major_formatter(PercentFormatter(100, decimals=1))
    axes[1].yaxis.set_major_formatter(PercentFormatter(100, decimals=1))
    axes[1].yaxis.set_major_locator(MaxNLocator(5))
    for ax in axes:
        ax.grid(axis="y", alpha=.22)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "iterations_and_latency.png", dpi=175)
    plt.close(fig)


def ancestor_evidence():
    counts = json.loads((ROOT / "oracle_dev/summary.json").read_bytes())["outcomes"]["all"]
    fig, ax = plt.subplots(figsize=(7.4, 3.8), layout="constrained")
    for prefix, color, offset, label in [("true", BLUE, -.18, "Correct value"),
                                         ("wrong", ORANGE, .18, "Wrong value")]:
        heights = [counts["correct"][f"{prefix}_{pos}"] for pos in ("early", "middle", "late")]
        bars = ax.bar([i + offset for i in range(3)], heights, .32, color=color, label=label)
        ax.bar_label(bars, padding=3)
    for key, style, label in [("none", "--", "No hint"), ("irrelevant", ":", "Unused register")]:
        value = counts["correct"][key]
        ax.axhline(value, color=GRAY, linestyle=style, lw=1.3, label=f"{label} ({value})")
    ax.set(title="External intermediate values on 64 development programs",
           ylabel="Programs answered correctly", xticks=[0, 1, 2], xticklabels=["Early", "Middle", "Late"],
           xlabel="Supplied ancestor on the queried dependency path", ylim=(0, counts["n"] + 6))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left", ncols=2, fontsize=9)
    fig.savefig(OUT / "oracle_ancestor_evidence.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    performance()
    ancestor_evidence()
