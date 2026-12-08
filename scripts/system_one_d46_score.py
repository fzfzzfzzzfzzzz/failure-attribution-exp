"""Score frozen D4/D6 predictions on paired programs and plot fixed-cohort depth curves."""
import argparse
import csv
from collections import defaultdict
from itertools import combinations
import json
import math
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np

from kev_menu_paired_prepare import read_rows, sha


CONDITIONS = ("oracle", "wrong", "irrelevant")
SEED = 20261203
DRAWS = 10000


def check(condition, message):
    if not condition:
        raise ValueError(message)


def index(rows, get_key, name):
    out = {}
    for row in rows:
        k = get_key(row)
        check(k not in out, f"Duplicate {name}: {k}")
        out[k] = row
    check(out, f"Empty {name}")
    return out


def row_key(r):
    return r["qid"], r["cut"], r["condition"]


def gold_ids(row):
    gold = row["gold"]
    return {gold} if isinstance(gold, str) else set(gold)


def load_panel(public_file, labels_file):
    public = index(read_rows(public_file), row_key, "public item-condition")
    labels = index(read_rows(labels_file), lambda r: r["qid"], "label qid")
    check({r["qid"] for r in public.values()} == labels.keys(), "Label/panel qids differ")
    cohorts = defaultdict(list)
    cuts = defaultdict(set)
    for (qid, cut, condition), row in public.items():
        base = public[qid, 0, "none"]
        task, depth = base["task"], base["depth"]
        check(task in ("chain", "dag") and isinstance(depth, int) and depth >= 1, f"Bad task/depth for {qid}")
        check(condition in ("none", *CONDITIONS), f"Unknown condition {condition}")
        check(row["candidates"] == base["candidates"] and row["depth"] == depth and row["task"] == task,
              f"Inconsistent public task/choices for {qid}")
        check(isinstance(cut, int) and 0 <= cut <= depth and row["remaining_depth"] == depth - cut,
              f"Bad cut/remaining depth for {qid}")
        if condition == "none":
            check(cut == 0, f"Unexpected duplicate no-intervention row for {qid}")
            cohorts[task, depth].append(qid)
            ids = [c["id"] for c in base["candidates"]]
            gold = gold_ids(labels[qid])
            check(0 < len(gold) <= len(set(ids)) == len(ids) and set(gold) <= set(ids), f"Bad gold/menu {qid}")
        else:
            cuts[qid].add(cut)
            check(all((qid, cut, c) in public for c in CONDITIONS), f"Incomplete controls {qid}, cut {cut}")
    for cohort, qids in cohorts.items():
        check(all(cuts[q] == cuts[qids[0]] for q in qids), f"Changing cohorts across cuts in {cohort}")
        qids.sort()
    return public, labels, cohorts, cuts


def load_predictions(paths, public):
    groups = defaultdict(list)
    for path in paths:
        for r in read_rows(path):
            groups[r["model"], r["method"], r.get("seed", 0)].append(r)
    check(groups, "No predictions")
    records = {}
    for identity, group in groups.items():
        keyed = index(group, row_key, f"prediction for {identity}")
        check(keyed.keys() == public.keys(), f"Incomplete or unmatched panel {identity}: "
              f"{len(public.keys()-keyed.keys())} missing, {len(keyed.keys()-public.keys())} extra")
        for k, r in keyed.items():
            row = public[k]
            order = [c["id"] for c in row["candidates"]]
            check(all(r.get(f, row[f]) == row[f] for f in ("task", "depth", "remaining_depth")),
                  f"Prediction stratum differs from public panel for {identity}, {k}")
            check(r.get("order", order) == order, f"Option order differs for {identity}, {k}")
            check(r["prediction"] is None or r["prediction"] in order, f"Unknown prediction {identity}, {k}")
            if "logits" in r:
                z = r["logits"]
                z = [z[c] for c in order] if isinstance(z, dict) else z
                check(len(z) == len(order) and np.isfinite(z).all() and order[int(np.argmax(z))] == r["prediction"],
                      f"Logits disagree with prediction {identity}, {k}")
            check(isinstance(r["tokens"], int) and r["tokens"] > 0, f"Missing/invalid input length {identity}, {k}")
            if k[2] in CONDITIONS:
                oracle = keyed[k[0], k[1], "oracle"]
                check(r["tokens"] == oracle["tokens"], f"Control length mismatch {identity}, {k}")
                check(all(r.get(f) == oracle.get(f) for f in ("candidate_positions", "decision_position")),
                      f"Control positions differ for {identity}, {k}")
        records[identity] = keyed
    return records


def execution_parity(records):
    audits = []
    for left, right in combinations(sorted(records), 2):
        if not (left[:1] == right[:1] or left[1] == right[1] == "native"):
            continue
        hashes = []
        native_argmax_matches, max_errors = [], []
        for k, a in records[left].items():
            b = records[right][k]
            if "input_ids_sha256" in a and "input_ids_sha256" in b:
                hashes.append(a["input_ids_sha256"] == b["input_ids_sha256"])
            if left[0] == right[0] and "native" in (left[1], right[1]):
                native, head = (a, b) if left[1] == "native" else (b, a)
                if "logits" in native and "native_logits" in head:
                    base_z = np.asarray(native["logits"], dtype=float)
                    tapped_z = np.asarray(head["native_logits"], dtype=float)
                    check(tapped_z.shape == base_z.shape and np.isfinite(tapped_z).all(), f"Invalid tapped logits {k}")
                    native_argmax_matches.append(np.argmax(base_z) == np.argmax(tapped_z))
                    max_errors.append(float(np.abs(base_z-tapped_z).max()))
        audits.append(dict(left=left, right=right, input_hash_pairs=len(hashes), identical_input_hashes=sum(hashes),
                           tapped_native_pairs=len(max_errors), identical_native_argmax=int(sum(native_argmax_matches)),
                           max_native_logit_abs_difference=max(max_errors, default=None)))
    return audits


def stratified_interval(blocks):
    """Resample programs independently within each depth, then average stratum means equally."""
    rng = np.random.default_rng(SEED)
    draws = np.zeros(DRAWS)
    for values in blocks:
        unique, counts = np.unique(values, return_counts=True)
        weights = rng.multinomial(len(values), counts / len(values), size=DRAWS)
        draws += (weights @ unique) / len(values)
    return tuple(float(x) for x in np.quantile(draws / len(blocks), [.025, .975]))


def accuracy_interval(values):
    if not np.isin(values, [0, 1]).all():
        return stratified_interval([values])
    p, n, z = np.mean(values), len(values), 1.959963984540054
    center = p + z*z/(2*n)
    half = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))
    return max(0, (center-half)/(1+z*z/n)), min(1, (center+half)/(1+z*z/n))


def model_order(arm):
    model, method = arm
    size = re.search(r"(\d+)\s*b", model.lower())
    return (int(size[1]) if size else math.inf, model, method != "native", method)


def score(public, labels, cohorts, cuts, records):
    arms = sorted({(m, a) for m, a, _ in records}, key=model_order)
    panel, contrasts, matrices = [], [], {}
    for (task, depth), qids in sorted(cohorts.items()):
        stages = sorted(cuts[qids[0]])
        cells = [(0, "none"), *((c, condition) for c in stages for condition in CONDITIONS)]
        matrix = {}
        matrices[task, depth] = matrix
        for arm in arms:
            replicates = [table for (m, a, _), table in records.items() if (m, a) == arm]
            for cut, condition in cells:
                samples, invalid = [], 0
                for q in qids:
                    acceptable = gold_ids(labels[q])
                    guesses = [table[q, cut, condition]["prediction"] for table in replicates]
                    samples.append(np.mean([p in acceptable for p in guesses]))
                    invalid += guesses.count(None)
                v = np.asarray(samples)
                matrix[arm, cut, condition] = v
                lo, hi = accuracy_interval(v)
                panel.append(dict(task=task, depth=depth, cut=cut, remaining_depth=depth-cut, condition=condition,
                                  model=arm[0], method=arm[1], n=len(qids), seeds=len(replicates),
                                  correct=float(v.sum()), accuracy=float(v.mean()), ci_low=lo, ci_high=hi,
                                  invalid_predictions=invalid,
                                  chance=float(np.mean([len(gold_ids(labels[q])) / len(public[q,0,"none"]["candidates"])
                                                        for q in qids]))))

        def compare(kind, left, right, reference_cut=None):
            delta = matrix[left] - matrix[right]
            if reference_cut is not None:
                delta -= matrix[left[0], reference_cut, "oracle"] - matrix[right[0], reference_cut, "oracle"]
            lo, hi = stratified_interval([delta])
            contrasts.append(dict(task=task, depth=depth, contrast=kind, left_model=left[0][0], left_method=left[0][1],
                                  left_cut=left[1], left_remaining=depth-left[1], left_condition=left[2],
                                  right_model=right[0][0], right_method=right[0][1], right_cut=right[1],
                                  right_remaining=depth-right[1], right_condition=right[2], reference_cut=reference_cut,
                                  n=len(qids), delta=float(delta.mean()), ci_low=lo, ci_high=hi))

        for arm in arms:
            for cut in stages:
                for control in ("none", "wrong", "irrelevant"):
                    compare("oracle_minus_control", (arm, cut, "oracle"), (arm, 0 if control == "none" else cut, control))
            for earlier, later in zip(stages, stages[1:]):
                compare("adjacent_oracle_cuts", (arm, later, "oracle"), (arm, earlier, "oracle"))
        for smaller, larger in combinations(arms, 2):
            if smaller[1] == larger[1] == "native":
                kind = "native_scale"
            elif smaller[0] == larger[0] and smaller[1] == "native":
                kind = "head_minus_native"
            elif smaller[0] == larger[0] and (smaller[1], larger[1]) == ("d3_k1_truncated", "d3_k2"):
                kind = "same_checkpoint_k2_minus_k1"
            else:
                continue
            for cut, condition in cells:
                compare(kind, (larger, cut, condition), (smaller, cut, condition))
            positive = [s for s in stages if depth-s >= 1]
            if positive:
                reference = max(positive)
                for cut in positive:
                    if cut != reference:
                        compare(kind+"_depth_interaction", (larger, cut, "oracle"), (smaller, cut, "oracle"), reference)
    return arms, panel, contrasts, matrices


def pooled_score(arms, matrices):
    output = []
    for task in sorted({task for task, _ in matrices}):
        strata = [(d, m) for (t, d), m in sorted(matrices.items()) if t == task]

        def summarize(contrast, left, right=None, reference_remaining=None, require_remaining=None):
            left_arm, left_cond, left_r = left
            right_arm, right_cond, right_r = right if right else ((None, None), None, None)
            depths, left_values, right_values, effects = [], [], [], []
            reference_left_values, reference_right_values = [], []
            for depth, matrix in strata:
                left_key = left_arm, (0 if left_cond == "none" else depth-left_r), left_cond
                right_key = right_arm, (0 if right_r is None else depth-right_r), right_cond
                if left_key not in matrix or (right and right_key not in matrix):
                    continue
                if require_remaining is not None and (left_arm, depth-require_remaining, "oracle") not in matrix:
                    continue
                left_v = matrix[left_key]
                effect = left_v.copy()
                if right:
                    right_v = matrix[right_key]
                    effect -= right_v
                if reference_remaining is not None:
                    keys = [(arm, depth-reference_remaining, cond)
                            for arm, cond in ((left_arm, left_cond), (right_arm, right_cond))]
                    if not all(k in matrix for k in keys):
                        continue
                    effect -= matrix[keys[0]] - matrix[keys[1]]
                    reference_left_values.append(matrix[keys[0]].mean())
                    reference_right_values.append(matrix[keys[1]].mean())
                depths.append(depth)
                left_values.append(left_v)
                if right:
                    right_values.append(right_v)
                effects.append(effect)
            if not effects:
                return
            estimate = float(np.mean([v.mean() for v in effects]))
            lo, hi = stratified_interval(effects)
            output.append(dict(task=task, contrast=contrast, left_model=left_arm[0], left_method=left_arm[1],
                               left_condition=left_cond, left_remaining=left_r, right_model=right_arm[0],
                               right_method=right_arm[1], right_condition=right_cond, right_remaining=right_r,
                               reference_remaining=reference_remaining,
                               reference_left_accuracy=float(np.mean(reference_left_values)) if reference_left_values else None,
                               reference_right_accuracy=float(np.mean(reference_right_values)) if reference_right_values else None,
                               original_depths=",".join(map(str, depths)), stratum_n=",".join(str(len(v)) for v in effects),
                               n=sum(map(len, effects)), left_correct=sum(float(v.sum()) for v in left_values),
                               left_accuracy=float(np.mean([v.mean() for v in left_values])),
                               right_correct=sum(float(v.sum()) for v in right_values) if right else None,
                               right_accuracy=float(np.mean([v.mean() for v in right_values])) if right else None,
                               estimate=estimate, ci_low=lo, ci_high=hi))

        for arm in arms:
            summarize("untreated_accuracy", (arm,"none",None))
            for name in ("none","wrong","irrelevant"):
                summarize("oracle1_minus_control", (arm,"oracle",1), (arm,name,None if name=="none" else 1))
            summarize("oracle1_minus_oracle2", (arm,"oracle",1), (arm,"oracle",2))
            for control in ("irrelevant","wrong"):
                summarize("oracle_control_depth_interaction", (arm,"oracle",1), (arm,control,1), reference_remaining=2)
        for smaller, larger in combinations(arms, 2):
            if smaller[1] == larger[1] == "native":
                summarize("native_scale", (larger,"none",None), (smaller,"none",None))
                for residual in (1,2):
                    summarize("native_scale", (larger,"oracle",residual), (smaller,"oracle",residual))
                summarize("native_scale_residual1_on_both_cuts", (larger,"oracle",1), (smaller,"oracle",1),
                          require_remaining=2)
                summarize("native_scale_depth_interaction", (larger,"oracle",2), (smaller,"oracle",2),
                          reference_remaining=1)
            if smaller[0] != larger[0] or larger[1] != "d3_k2" or smaller[1] not in ("native","d3_k1_truncated"):
                continue
            kind = "head_minus_native" if smaller[1]=="native" else "same_checkpoint_k2_minus_k1"
            for condition, remaining in [("none",None), *((c,1) for c in CONDITIONS), ("oracle",2)]:
                summarize(kind, (larger,condition,remaining), (smaller,condition,remaining))
            summarize(kind+"_untreated_residual1_cohort", (larger,"none",None), (smaller,"none",None), require_remaining=1)
            summarize(kind+"_depth_interaction", (larger,"oracle",2), (smaller,"oracle",2), reference_remaining=1)
    return output


def summarize_latency(records, public, files):
    if files:
        raw = [r for path in files for r in read_rows(path)]
        source = "dedicated"
    else:
        raw = [r for table in records.values() for r in table.values() if r.get("seconds") is not None]
        source = "predictions"
    groups = defaultdict(list)
    known = {(m, a) for m, a, _ in records}
    for r in raw:
        arm = r["model"], r["method"]
        check(arm in known and math.isfinite(r["seconds"]) and r["seconds"] > 0, f"Bad timing {arm}")
        check(r.get("batch_size", r.get("batch", 1)) == 1, "Singleton timings required; separate batched throughput")
        groups[(*arm, "all", "all", "all", "all")].append(r["seconds"]*1000)
        if all(k in r for k in ("qid", "cut", "condition")):
            q = public[row_key(r)]
            groups[(*arm, q["task"], q["depth"], q["remaining_depth"], r["condition"])].append(r["seconds"]*1000)
    result = []
    for (m, a, task, depth, rem, condition), times in groups.items():
        result.append(dict(model=m, method=a, source=source, task=task, depth=depth, remaining_depth=rem,
                           condition=condition, requests=len(times), mean_ms=float(np.mean(times)),
                           p50_ms=float(np.median(times)), p95_ms=float(np.quantile(times, .95))))
    return result


def arm_label(arm):
    names = {"d3_k2": "D3 K=2", "d3_k1_truncated": "D3 K=1 (truncated)"}
    return arm[0] if arm[1] == "native" else f"{arm[0]} {names.get(arm[1], arm[1])}"


def plot_controls(panel, arms, out):
    depth4 = [r for r in panel if r["depth"] == 4]
    if not depth4:
        return
    tasks = sorted({r["task"] for r in depth4})
    fig, axes = plt.subplots(len(tasks), len(arms), sharex=True, sharey=True, squeeze=False,
                             figsize=(2.85*len(arms)+.9, 2.25*len(tasks)+1.2), layout="constrained")
    appearance = {"oracle": ("#146c66","o","-","Oracle"), "wrong": ("#b45320","s","--","Wrong state"),
                  "irrelevant": ("#6f5494","^",":","Irrelevant state")}
    handles = [Line2D([],[],color=color,marker=marker,ls=style,label=label)
               for color, marker, style, label in appearance.values()]
    handles.append(Line2D([],[],color="#4e5255",mfc="white",marker="D",ls="-.",
                          label="No intervention (4 steps)"))
    for i, task in enumerate(tasks):
        for j, arm in enumerate(arms):
            ax = axes[i,j]
            subset = [r for r in depth4 if r["task"] == task and (r["model"],r["method"]) == arm]
            base = next(r for r in subset if r["condition"] == "none")
            ax.axhline(base["accuracy"],ls="-.",color="#4e5255",lw=1.2)
            ax.errorbar([base["depth"]], [base["accuracy"]],
                        yerr=[[max(0,base["accuracy"]-base["ci_low"])],[max(0,base["ci_high"]-base["accuracy"])]],
                        marker="D",mfc="white",color="#4e5255",markersize=4,capsize=2,elinewidth=.7)
            for idx, (cond, (color, marker, style, _)) in enumerate(appearance.items()):
                rows = sorted((r for r in subset if r["condition"] == cond),key=lambda r:r["remaining_depth"])
                p = np.array([r["accuracy"] for r in rows])
                err = [np.maximum(0, p-[r["ci_low"] for r in rows]), np.maximum(0,[r["ci_high"] for r in rows]-p)]
                xs = np.array([r["remaining_depth"] for r in rows])
                ax.errorbar(xs+.06*(idx-1), p, yerr=err, color=color, marker=marker, ls=style, markersize=4,
                            capsize=2, elinewidth=.6, lw=1.3)
            if i == 0:
                ax.set_title(arm_label(arm), fontsize=9)
            if j == 0:
                ax.set_ylabel(f"{task.upper()}\nAccuracy")
            ax.set_xticks(sorted({r["remaining_depth"] for r in subset}))
            ax.set_ylim(-.035,1.035)
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.grid(axis="y", alpha=.2)
            ax.spines[["top","right"]].set_visible(False)
    fig.supxlabel("Remaining steps if the supplied state is correct · original depth 4", fontsize=11)
    fig.legend(handles=handles, loc="outside upper center", ncols=min(len(arms)+1,4), frameon=False, fontsize=9)
    fig.savefig(out/"d6_controls_depth4.png", dpi=175, bbox_inches="tight")
    plt.close(fig)


def draw(panel, arms, out):
    tasks = sorted({r["task"] for r in panel})
    depths = sorted({r["depth"] for r in panel})
    fig4, ax4 = plt.subplots(1, len(tasks), figsize=(4.2*len(tasks), 3.7), squeeze=False, layout="constrained")
    fig6, ax6 = plt.subplots(len(tasks), len(depths), figsize=(3.0*len(depths)+.8, 2.6*len(tasks)+1.1),
                             squeeze=False, layout="constrained")
    handles = []
    for i, arm in enumerate(arms):
        color = ("#275f8a", "#c06022", "#20826d", "#82458b", "#5b616b")[i % 5]
        style = "-" if arm[1] == "native" else "--"
        label = arm_label(arm)
        handles.append(Line2D([], [], color=color, ls=style, marker="o", lw=1.5, label=label))
        group = [r for r in panel if (r["model"],r["method"]) == arm]
        offset = (i-(len(arms)-1)/2)*min(.055,.18/len(arms))

        def points(ax, rows, x, marker, ls):
            rows = sorted(rows, key=lambda r: r[x])
            if rows:
                avg = np.array([r["accuracy"] for r in rows])
                err = [np.maximum(0, avg-[r["ci_low"] for r in rows]), np.maximum(0, [r["ci_high"] for r in rows]-avg)]
                ax.errorbar(np.array([r[x] for r in rows])+offset, avg, yerr=err, capsize=2, color=color,
                            lw=1.4, elinewidth=.7, marker=marker, mfc="white" if marker=="s" else color,
                            ls=ls, markersize=4, zorder=2)

        for j, task in enumerate(tasks):
            task_rows = [r for r in group if r["task"] == task]
            points(ax4[0,j], [r for r in task_rows if r["condition"]=="none"], "depth", "o", style)
            for k, depth in enumerate(depths):
                ax = ax6[j,k]
                cohort = [r for r in task_rows if r["depth"] == depth]
                if not cohort:
                    ax.set_axis_off()
                    continue
                points(ax, [r for r in cohort if r["condition"]=="oracle"], "remaining_depth", "o", style)
                points(ax, [r for r in cohort if r["condition"]=="none"], "remaining_depth", "s", "none")
                task_title = "DAG" if task == "dag" else task.capitalize()
                ax.set_title(f"{task_title} · initial depth {depth}", fontsize=10)
                ax.set_xlim(-.2 if any(r["remaining_depth"] == 0 for r in cohort) else .72, depth+.28)
                ax.set_xticks(sorted({r["remaining_depth"] for r in cohort}))
    for j, task in enumerate(tasks):
        ax4[0,j].set(title="DAG" if task == "dag" else task.capitalize(),
                     xticks=sorted({r["depth"] for r in panel if r["task"]==task}))
    for fig, axes, xlabel in ((fig4,ax4,"Original reasoning depth · no intervention"),
                              (fig6,ax6,"Remaining reasoning depth")):
        for ax in axes.flat:
            ax.set_ylim(-.025,1.025)
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.grid(axis="y", alpha=.2)
            ax.spines[["top","right"]].set_visible(False)
        fig.supxlabel(xlabel, fontsize=11)
        fig.supylabel("Accuracy", fontsize=11)
    fig4.legend(handles=handles, loc="outside upper center", ncols=min(4,len(handles)), frameon=False, fontsize=9)
    extra = [Line2D([],[],marker="s",mfc="white",ls="none",color="#555",label="No intervention"),
             Line2D([],[],marker="o",ls="none",color="#555",label="Oracle")]
    fig6.legend(handles=handles+extra, loc="outside upper center", ncols=min(4,len(handles)+2), frameon=False, fontsize=9)
    for fig, name in ((fig4,"d4_accuracy.png"),(fig6,"d6_remaining_depth.png")):
        fig.savefig(out/name, dpi=175, bbox_inches="tight")
        plt.close(fig)
    plot_controls(panel, arms, out)


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else fields)
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--public", type=Path, required=True)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--predictions", type=Path, required=True, nargs="+")
    p.add_argument("--timings", type=Path, nargs="*", default=[])
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    public, labels, cohorts, cuts = load_panel(args.public, args.labels)
    records = load_predictions(args.predictions, public)
    audits = execution_parity(records)
    arms, panel, contrasts, matrices = score(public, labels, cohorts, cuts, records)
    pooled = pooled_score(arms, matrices)
    latency = summarize_latency(records, public, args.timings)
    args.out.mkdir(exist_ok=True, parents=True)
    write_csv(args.out/"accuracy.csv", panel, [])
    write_csv(args.out/"paired.csv", contrasts, ["task","depth","contrast","n","delta","ci_low","ci_high"])
    write_csv(args.out/"pooled.csv", pooled, ["task","contrast","n","estimate","ci_low","ci_high"])
    write_csv(args.out/"latency.csv", latency, ["model","method","source","task","depth","remaining_depth",
                                               "condition","requests","mean_ms","p50_ms","p95_ms"])
    draw(panel, arms, args.out)
    expected = [("Kev-4B","native"), ("Kev-9B","native"), ("Kev-27B","native"),
                ("Kev-4B","d3_k2"), ("Kev-4B","d3_k1_truncated")]
    observed = {(m.lower(), a.lower()) for m,a in arms}
    files = [args.public, args.labels, *args.predictions, *args.timings]
    root = Path(__file__).resolve().parents[1]
    def display_path(path):
        resolved = path.resolve()
        return (resolved.relative_to(root) if resolved.is_relative_to(root) else resolved).as_posix()
    manifest = dict(input_sha256=[dict(file=display_path(f), sha256=sha(f)) for f in files], script_sha256=sha(Path(__file__)),
                    n_programs=len(labels), public_conditions=len(public), prediction_rows=sum(map(len, records.values())),
                    execution_parity=audits,
                    arms=[dict(model=m,method=a,seeds=sorted(s for mm,aa,s in records if (mm,aa)==(m,a))) for m,a in arms],
                    missing=[dict(model=m,method=a) for m,a in expected if (m.lower(),a.lower()) not in observed],
                    interval=f"Pointwise paired percentile bootstrap, {DRAWS} draws, seed {SEED}, one original program per "
                             "draw within fixed task and initial depth, training seeds averaged within program. "
                             "Group accuracy uses Wilson for binary observations or a program bootstrap for seed means.",
                    pooled="Within task, select original-depth strata observing both conditions; pair by program. "
                           "Estimate and CI weight each included stratum equally. Counts sum the original programs, "
                           "with correctness averaged over training seeds. CI is a stratified percentile bootstrap.",
                    control_depth_sensitivity="Within each program compute (oracle minus matched control) at residual "
                                              "one minus the same contrast at residual two. The two cut lengths may differ; "
                                              "oracle and control must have the same token length within each cut.",
                    depth_interaction="(left minus right at displayed oracle cut) minus (left minus right at shortest "
                                      "strictly positive remaining oracle depth in the same cohort).",
                    latency_source="dedicated" if args.timings else "prediction rows with seconds",
                    latency_unmeasured=[dict(model=m,method=a) for m,a in arms
                                        if not any((r["model"],r["method"])==(m,a) for r in latency)])
    (args.out/"summary.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    print(f"{len(labels)} original programs; {len(records)} complete model/method/seed panels; {len(contrasts)} paired contrasts.")


if __name__ == "__main__":
    main()
