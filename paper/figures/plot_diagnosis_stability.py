"""Reconstruct the matched order experiment and render its paired outcomes."""
from collections import Counter, defaultdict
import json
from pathlib import Path

import matplotlib.pyplot as plt

FIGURES = Path(__file__).resolve().parent
RESULTS = FIGURES.parents[1] / "results"


def who_predictions(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["dataset"] == "Who&When":
                yield row


def rotations(order):
    count = min(5, len(order))
    for index in range(count):
        offset = index * len(order) // count
        yield order[offset:] + order[:offset]


def pooled_choice(rows):
    totals = dict.fromkeys(rows[0]["order"], 0.0)
    for row in rows:
        for step, score in zip(row["order"], row["logits"], strict=True):
            totals[step] += score
    highest = max(totals.values())
    winners = [step for step, score in totals.items() if score == highest]
    assert len(winners) == 1
    return winners[0]


def agreement_changes(model):
    direct = defaultdict(dict)
    for row in who_predictions(RESULTS / "kev_menu_followup_20261204" / "phase2"
                               / model / "predictions.jsonl"):
        if row["view_id"].startswith("reorder_"):
            direct[row["qid"]][tuple(row["order"])] = row
    reverse = defaultdict(dict)
    for row in who_predictions(RESULTS / "kev_scale_stability_20261203"
                               / model / "predictions.jsonl"):
        if row["qid"] in direct:
            reverse[row["qid"]][tuple(row["order"])] = row
    changes = Counter()
    for qid, views in direct.items():
        order = next(key for key, row in views.items() if row["view_id"] == "reorder_0")
        forward_rows = [views[key] for key in rotations(order)]
        reverse_rows = [reverse[qid][key] for key in rotations(order[::-1])]
        baseline = reverse[qid][order]
        assert baseline["input_ids_sha256"] == forward_rows[0]["input_ids_sha256"]
        assert baseline["logits"] == forward_rows[0]["logits"]
        before = forward_rows[0]["prediction"] == reverse_rows[0]["prediction"]
        after = pooled_choice(forward_rows) == pooled_choice(reverse_rows)
        changes[before, after] += 1
    assert sum(changes.values()) == 72
    return changes


def draw():
    outcomes = [(False, True), (True, False), (True, True), (False, False)]
    categories = ["Gained agreement", "Lost agreement", "Agreed in both", "Disagreed in both"]
    models = [
        ("KEV-9B", agreement_changes("kev9"), "#24586a", "#24586a"),
        ("KEV-27B", agreement_changes("kev27"), "#c7d4d9", "#425b65"),
    ]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(3.35, 2.29))
    fig.subplots_adjust(left=.354, right=.975, top=.83, bottom=.20)
    centers = [3.2, 2.2, 1.0, 0.0]
    for (model, changes, face, edge), offset in zip(models, [.17, -.17], strict=True):
        counts = [changes[key] for key in outcomes]
        bars = ax.barh([x + offset for x in centers], counts, height=.28, label=model,
                       color=face, edgecolor=edge, linewidth=.65, zorder=3)
        for bar, count in zip(bars, counts, strict=True):
            ax.text(count + .9, bar.get_y() + bar.get_height() / 2, str(count),
                    va="center", fontsize=8, color="#232527")
        print(model, dict(zip(categories, counts)))
    ax.set(yticks=centers, yticklabels=categories, xticks=[0, 10, 20, 30, 40],
           xlim=(0, 46), ylim=(-.45, 3.65), xlabel="Number of traces")
    ax.tick_params(axis="y", length=0, pad=5)
    ax.tick_params(axis="x", length=2.0, color="#666666", labelsize=7.6)
    ax.xaxis.label.set_size(8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#a3a3a3")
    ax.spines["bottom"].set_linewidth(.6)
    ax.grid(axis="x", color="#dedede", linewidth=.5, zorder=0)
    ax.legend(loc="lower left", bbox_to_anchor=(-.03, 1.015), ncol=2, frameon=False,
              fontsize=8.2, handlelength=1.3, handleheight=.7, columnspacing=1.5,
              handletextpad=.5, borderaxespad=0)
    fig.savefig(FIGURES / "diagnosis_stability.pdf", metadata={"Creator": "Matplotlib"})
    fig.savefig(FIGURES / "diagnosis_stability.png", dpi=350)
    plt.close(fig)


if __name__ == "__main__":
    draw()
