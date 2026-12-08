"""Render the Who&When-Pro motivating example from its archived model outputs."""

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "results"
CASE = "gaia_magentic-one_0131"


def read_case(relative_path):
    with (RESULTS / relative_path).open(encoding="utf-8") as rows:
        return next(row for row in map(json.loads, rows) if row["trace_id"] == CASE)


def draw():
    case = read_case("kev_qwen_flip_20261128/public_cases.jsonl")
    pred = read_case("kev_qwen_flip_20261128/kev_reference.jsonl")
    labels = read_case("kev_unfinetuned_dev/evaluation/dev_labels.jsonl")
    assert list(case["full_criteria"]) == ["s0001", "s0002", "s0003"]
    assert list(case["reduced_criteria"]) == ["s0002", "s0003"]
    assert labels["benchmark_gold_steps"] == ["s0003"]
    assert pred["full_choice"] == "s0003" and pred["reduced_choice"] == "s0002"

    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 8.5, "pdf.fonttype": 42, "svg.fonttype": "none",
    })
    width, height = 234, 158
    fig = plt.figure(figsize=(width / 72, height / 72), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0))
    ax.axis("off")
    ink, grey, rule = "#202731", "#515A63", "#AEB6BB"
    colors = {"s0001": grey, "s0002": "#984823", "s0003": "#07596F"}

    def text(x, y, label, **style):
        options = {"ha": "left", "va": "center", "color": ink}
        ax.text(x, y, label, **(options | style))

    text(1, 6, "Execution record visible in both calls", weight="bold", size=9)
    ax.plot([7, 7], [21, 53], color=rule, lw=0.85, zorder=1)
    trace = [
        ("s0001", "Coordinator sets the answer format."),
        ("s0002", "Coder gives “right” as the opposite of “left.”"),
        ("s0003", "Coordinator changes the answer to “arrived.”"),
    ]
    for (step, action), y in zip(trace, [21, 37, 53]):
        ax.add_patch(Circle((7, y), 5.65, fc="white", ec=colors[step], lw=1.0, zorder=2))
        text(7, y, str(int(step[1:])), ha="center", weight="bold", size=8, color=colors[step])
        text(18, y, action)
    text(18, 64.5, "Annotated cause of failure", color=colors["s0003"], style="italic", size=8)
    ax.plot([1, width - 1], [75, 75], color=rule, lw=0.6)

    text(1, 86, "All steps eligible", weight="bold")
    text(width - 1, 86, "Step 1 excluded", ha="right", weight="bold")
    row_y = [102, 119, 136]
    left, right = 82, 151
    columns = [pred["full_probs"], pred["reduced_probs"]]
    rankings = [sorted(scores, key=scores.get, reverse=True) for scores in columns]
    for k, (scores, ranking) in enumerate(zip(columns, rankings)):
        for i, step in enumerate(ranking):
            pct = f"{scores[step] * 100:.1f}%"
            anchor = "right" if k else "left"
            weight = "bold" if i == 0 else "normal"
            text(width - 1 if k else 1, row_y[i], f"Step {int(step[1:])}   {pct}",
                 ha=anchor, weight=weight, color=colors[step])
    for original_rank, step in enumerate(rankings[0]):
        y = row_y[original_rank]
        if step not in rankings[1]:
            ax.plot([left, left + 14], [y, y], color=grey, lw=0.9, ls=(0, (2, 1.5)))
            ax.plot(left + 16, y, marker="x", ms=4, color=grey, mew=1)
            continue
        target_y = row_y[rankings[1].index(step)]
        ax.plot([left, right], [y, target_y], color=colors[step], lw=1.5,
                ls="-" if step == "s0003" else (0, (3, 1.5)))
        ax.plot([left, right], [y, target_y], marker="o", linestyle="none", color=colors[step], ms=3.5)
    text(1, 151, "Entries ranked by KEV-4B probability. Bold = selected.", size=8, color=grey)
    fig.savefig(HERE / "pruning_case.pdf", metadata={"Title": "Failure attribution before and after excluding step 1"})
    fig.savefig(HERE / "pruning_case.png", dpi=360)
    plt.close(fig)


if __name__ == "__main__":
    draw()

