"""Cross-tabulate the same Who&When cases across the three shortlist sources."""
from collections import Counter, defaultdict
import csv
import itertools
import json

from external_pruning_analysis import ARMS, EXP
from kev_pruning_score_20261210 import bootstrap


METHODS = ("masprism_top3", "triage", "dependency")


def hit(row, stage):
    return row[stage + "_correct"] == "True"


def event(row):
    if not hit(row, "a") and hit(row, "c"):
        return "改对（原首选保留）" if row["a_retained"] == "True" else "改对（原首选已删）"
    if hit(row, "a") and not hit(row, "c"):
        return "标注仍在时改错" if row["gold_retained"] == "True" else "标注被剪掉"
    return "保持正确" if hit(row, "c") else "仍然错误"


def write_case_lists(out, by_id):
    lines = ["# 按轨迹核对 KEV 的改对和改错", "",
             "表内的步号从 1 开始，与 KEV 候选编号一致。每列按剪前、筛后沿用原分数、"
             "筛后重新打分给出三个选择。点击轨迹可查看原始日志。", ""]
    titles = ("MASPrism Top-3", "TRIAGE", "依赖追查")
    categories = ("改对（原首选保留）", "改对（原首选已删）", "标注仍在时改错", "标注被剪掉")
    for arm, name in zip(METHODS, titles):
        lines.extend([f"## {name}", ""])
        for category in categories:
            items = [r[arm] for _, r in sorted(by_id.items()) if event(r[arm]) == category]
            lines.extend([f"### {category}（{len(items)} 条）", ""])
            if not items:
                lines.extend(["本次未观察到。", ""])
                continue
            lines.extend(["| 轨迹 | 标注步 | 剪前 → 只筛选 → 重打分 | 任务摘录 |",
                          "|---|---:|---|---|"])
            for r in items:
                subset = "Algorithm-Generated" if r["subset"] == "algorithm_generated" else "Hand-Crafted"
                number = int(r["qid"].split("-")[-1])
                url = f"../../../vendor/who_when/Who%26When/{subset}/{number}.json"
                steps = " → ".join(str(int(r[s][1:])) if r[s] else "空" for s in "abc")
                gold = ", ".join(str(int(s[1:])) for s in json.loads(r["gold"]))
                question = " ".join(r["question"].split()).replace("|", "&#124;")
                excerpt = question if len(question) <= 105 else question[:102] + "…"
                lines.append(f"| [{r['qid']}]({url}) | {gold} | {steps} | {excerpt} |")
            lines.append("")
    (out / "case_lists.md").write_text("\n".join(lines) + "\n", encoding="utf8")

def plot_transitions(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, MaxNLocator
    from matplotlib.patches import Patch

    with (out / "summary.csv").open(encoding="utf8") as stream:
        results = {r["arm"]:r for r in csv.DictReader(stream)}
    labels, locations = [], []
    colors = ["#9E382C", "#EBAA91", "#1D625B", "#9CCDC5"]
    fig, ax = plt.subplots(figsize=(9.6, 5.8))
    max_count = 0
    for j, (key, controls) in enumerate(ARMS.items()):
        for offset, arm in enumerate(controls):
            r = results[arm]
            y = 3.55 * j + offset
            names = {"masprism":"MASPrism Top-3", "triage":"TRIAGE", "dependency":"Dependency endpoints"}
            labels.append((names[key], "Matched KEV Top-K", "Matched random")[offset])
            locations.append(y)
            xlo = sum(int(r[c]) for c in ("ac_harm_gold_retained", "ac_harm_gold_lost"))
            xhi = sum(int(r[c]) for c in ("ac_gain_a_retained", "ac_gain_a_lost"))
            max_count = max(max_count, xlo, xhi)
            for sign, fields, shading in [
                (-1, ("ac_harm_gold_retained", "ac_harm_gold_lost"), colors[:2]),
                (1, ("ac_gain_a_retained", "ac_gain_a_lost"), colors[2:])]:
                start = 0
                for field, color in zip(fields, shading):
                    count = int(r[field])
                    ax.barh(y, sign * count, left=sign * start, height=.66, color=color, zorder=2)
                    start += count
                if start:
                    ax.text(sign * (start + .55), y, str(start), va="center",
                            ha="left" if sign == 1 else "right", fontsize=9)
    ax.set_yticks(locations, labels)
    for i, label in enumerate(ax.get_yticklabels()):
        if i % 3 == 0:
            label.set_fontweight("bold")
    ax.invert_yaxis()
    ax.set_xlim(-max_count-5, max_count+5)
    ax.axvline(0, color="#404040", linewidth=.9)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos: f"{abs(x):g}"))
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=10))
    ax.grid(axis="x", color="#dadada", lw=.6, zorder=0)
    ax.spines[["top","right","left"]].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.set_xlabel("Number of trajectories", labelpad=6)
    ax.set_title("Correct answers lost                                 Wrong answers corrected", fontsize=12, pad=12)
    fig.suptitle("KEV-4B attribution after pruning on 134 Who&When trajectories", fontsize=14)
    fig.subplots_adjust(top=.85, bottom=.235, left=.22, right=.96)
    handles = [Patch(facecolor=c, label=t) for c,t in zip(colors, (
        "Gold still selectable", "Gold removed", "Original choice still selectable", "Original choice removed"))]
    fig.legend(handles=handles, loc="lower center", ncols=2, frameon=False, bbox_to_anchor=(.52,.023))
    fig.savefig(out / "transitions.png", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    out = EXP / "analysis"
    with (out / "paired.csv").open(encoding="utf8") as stream:
        by_id = defaultdict(dict)
        for row in csv.DictReader(stream):
            by_id[row["qid"]][row["arm"]] = row
    assert len(by_id) == 134 and all(len(v) == 9 for v in by_id.values())
    with (EXP / "triage/trace_quality.jsonl").open(encoding="utf8") as stream:
        quality = {r["qid"]: r for r in map(json.loads, stream)}
    assert set(quality) == set(by_id)
    changed = []
    for qid, rows in sorted(by_id.items()):
        first = rows[METHODS[0]]
        assert all((r["qid"], r["gold"], r["a"], r["question"]) ==
                   (qid, first["gold"], first["a"], first["question"]) for r in rows.values())
        if not any(hit(rows[m], "a") != hit(rows[m], "c") for m in METHODS):
            continue
        record = {k:first[k] for k in ("qid", "question", "subset", "gold", "a")}
        record["triage_passes_matching_prompt_example"] = quality[qid]["copied_example_passes"]
        for method in METHODS:
            r = rows[method]
            record.update({method+"_outcome":event(r), method+"_menu":r["order"], method+"_b":r["b"],
                           method+"_c":r["c"]})
        changed.append(record)
    with (out / "case_index.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(changed[0]))
        writer.writeheader()
        writer.writerows(changed)
    joint = {}
    for left, right in itertools.combinations(METHODS, 2):
        pairs = [(r[left], r[right]) for r in by_id.values()]
        estimate = bootstrap([a for a,_ in pairs])
        comparable = [(a,b) for a,b in pairs if hit(a,"a") and
                      a["gold_retained"] == b["gold_retained"] == "True"]
        joint[left + "_vs_" + right] = dict(
            n=len(pairs), same_menu=sum(a["order"] == b["order"] for a,b in pairs),
            left_unique_final_hits=sum(hit(a,"c") and not hit(b,"c") for a,b in pairs),
            right_unique_final_hits=sum(hit(b,"c") and not hit(a,"c") for a,b in pairs),
            final_accuracy_difference_pp=estimate([int(hit(a,"c"))-int(hit(b,"c")) for a,b in pairs]),
            both_keep_original_correct=len(comparable),
            both_rescoring_harm=[a["qid"] for a,b in comparable if not hit(a,"c") and not hit(b,"c")],
            left_only_rescoring_harm=[a["qid"] for a,b in comparable if not hit(a,"c") and hit(b,"c")],
            right_only_rescoring_harm=[b["qid"] for a,b in comparable if hit(a,"c") and not hit(b,"c")])
        matched = [(a,b) for a,b in pairs if a["retained_k"] == b["retained_k"]]
        if matched:
            joint[left + "_vs_" + right]["same_k_subset"] = dict(
                n=len(matched), left_correct=sum(hit(a,"c") for a,b in matched),
                right_correct=sum(hit(b,"c") for a,b in matched))
    copy_strata = defaultdict(Counter)
    for qid, rows in by_id.items():
        count = quality[qid]["copied_example_passes"]
        r = rows["triage"]
        counts = copy_strata["zero" if count == 0 else "five" if count == 5 else "one_to_four"]
        counts.update(dict(n=1, gold_retained=int(r["gold_retained"] == "True"),
                           a_correct=int(hit(r,"a")), b_correct=int(hit(r,"b")), c_correct=int(hit(r,"c")),
                           rescued=int(not hit(r,"a") and hit(r,"c")),
                           harmed_gold_in=int(event(r) == "标注仍在时改错"),
                           correct_gold_in=int(hit(r,"a") and r["gold_retained"] == "True"),
                           harmed_gold_out=int(event(r) == "标注被剪掉")))
    exclusive = {}
    for source, topk, _ in ARMS.values():
        buckets = defaultdict(Counter)
        for rows in by_id.values():
            a, b = rows[source], rows[topk]
            key = ("source" if a["gold_retained"] == "True" else "") + ("_topk" if b["gold_retained"] == "True" else "")
            counts = buckets[key or "neither"]
            counts.update(dict(n=1, source_correct=int(hit(a,"c")), topk_correct=int(hit(b,"c"))))
        exclusive[source] = buckets
    with (EXP.parent / "pruning_literature_20261211/masprism/aligned.csv").open(encoding="utf-8-sig") as stream:
        masrank = {r["qid"]: json.loads(r["eligible_masprism_rank"])[0] for r in csv.DictReader(stream)}
    assert set(masrank) == set(by_id)
    records = [v["masprism_top3"] for v in by_id.values()]
    native = [masrank[r["qid"]] in json.loads(r["gold"]) for r in records]
    final = [hit(r,"c") for r in records]
    native_contrast = dict(native_first=sum(native), kev_rescored=sum(final),
                           native_only=sum(a and not b for a,b in zip(native,final)),
                           kev_only=sum(b and not a for a,b in zip(native,final)),
                           kev_minus_native_pp=bootstrap(records)([int(b)-int(a) for a,b in zip(native,final)]))
    (out/"case_comparisons.json").write_text(
        json.dumps(dict(changed_trajectories=len(changed), comparisons=joint, triage_example_matches=copy_strata,
                        masprism_native_first_vs_kev=native_contrast,
                        coverage_vs_equal_k=exclusive), ensure_ascii=False, indent=2)+"\n", encoding="utf8")
    write_case_lists(out, by_id)
    plot_transitions(out)
    print(f"Indexed {len(changed)} trajectories with an end-to-end correctness change across three methods.")


if __name__ == "__main__":
    main()
