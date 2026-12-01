"""Evaluate final voting on four views of the same archived dependency paths."""
import json
import sqlite3
from collections import Counter

from kev_final_confidence import LABELS, NATIVE as OLD_ROUTES, ROOT, indexed
from fa_exp.io import read_json, read_jsonl, write_json, write_jsonl


OUT = ROOT / "results/kev_original_pool4_20261128"
REPORT = ROOT / "reports/KEV_ORIGINAL_POOL4_20261128.md"
POLICIES = ("end_full", "end_path", "all_full", "all_path")
NAMES = {
    "initial": "初排第一名",
    "original": "原依赖追查终判",
    "end_full": "① 起点＋终点，读全轨迹",
    "end_path": "② 起点＋终点，读路径",
    "all_full": "③ 路径所有点，读全轨迹",
    "all_path": "④ 路径所有点，读路径",
}
LABELS_BY_NAME = {"strict": "gold_steps", "benchmark": "benchmark_gold_steps"}
PAIRS = (("end_full", "all_full"), ("end_path", "all_path"),
         ("end_full", "end_path"), ("all_full", "all_path"))


def join_inputs():
    native = indexed(read_jsonl(OUT / "native/results.jsonl"))
    old = indexed(read_jsonl(OLD_ROUTES))
    labels = indexed(read_jsonl(LABELS))
    if len(native) != 1181 or native.keys() != old.keys() or native.keys() != labels.keys():
        raise ValueError("Score only the complete, identical archived training cohort")
    records = []
    for tid, new in sorted(native.items()):
        archived = old[tid]
        seeds = archived["top3"]
        paths = [b["path"] for b in archived["branches"]["dependency"]]
        if seeds != new["top3"] or new["paths"] != paths or [p[0] for p in paths] != seeds:
            raise ValueError(f"{tid}: frozen route differs")
        end_pool = sorted(set(seeds) | {p[-1] for p in paths})
        all_pool = sorted({s for p in paths for s in p})
        moved = any(len(p) > 1 for p in paths)
        preds = {k: new["predictions"][k] for k in POLICIES}
        for policy, pred in preds.items():
            pool = end_pool if policy.startswith("end_") else all_pool
            if pred not in pool or (not moved and pred != seeds[0]):
                raise ValueError(f"{tid}: invalid {policy} choice or no-movement behavior")
        preds.update(initial=seeds[0], original=archived["predictions"]["dependency"])
        correct = {
            name: {k: pred in labels[tid][field] for k, pred in preds.items()}
            for name, field in LABELS_BY_NAME.items()
        }
        records.append(dict(trace_id=tid, top3=seeds, paths=paths, moved=moved,
                            end_pool=end_pool, all_pool=all_pool, pools_differ=end_pool != all_pool,
                            gold_steps=labels[tid]["gold_steps"],
                            benchmark_gold_steps=labels[tid]["benchmark_gold_steps"],
                            predictions=preds, correct=correct, keys=new["keys"]))
    return records


def compare(records, label, before, after):
    result = Counter()
    for row in records:
        a, b = row["correct"][label][before], row["correct"][label][after]
        result["wrong_to_correct"] += not a and b
        result["correct_to_wrong"] += a and not b
        result["both_correct"] += a and b
        result["both_wrong"] += not a and not b
        result["changed_step"] += row["predictions"][before] != row["predictions"][after]
    return {"n": len(records), **result,
            "net": result["wrong_to_correct"] - result["correct_to_wrong"]}


def label_summary(records, name):
    field = LABELS_BY_NAME[name]
    outside = [r for r in records if set(r[field]).isdisjoint(r["top3"])]
    different = [r for r in records if r["pools_differ"]]
    coverage = {}
    for pool in ("top3", "end_pool", "all_pool"):
        covered = [r for r in records if not set(r[field]).isdisjoint(r[pool])]
        coverage[pool] = {
            "covered": len(covered),
            "outside_top3_covered_ids": [r["trace_id"] for r in covered if set(r[field]).isdisjoint(r["top3"])],
        }
    metrics = {}
    for policy in NAMES:
        n_correct = sum(r["correct"][name][policy] for r in records)
        rescues = [r["trace_id"] for r in outside if r["correct"][name][policy]]
        metrics[policy] = dict(correct=n_correct, accuracy=n_correct / len(records),
                               outside_top3_rescued=len(rescues), outside_top3_rescued_ids=rescues,
                               vs_initial=compare(records, name, "initial", policy),
                               vs_original=compare(records, name, "original", policy))
    pairs = {}
    for before, after in PAIRS:
        changed_ballots = sum(r["keys"][before] != r["keys"][after] for r in records)
        pairs[f"{before}_to_{after}"] = {
            "all": compare(records, name, before, after),
            "different_pools": compare(different, name, before, after),
            "distinct_ballots": changed_ballots,
        }
        if before.startswith("end_") and after.startswith("all_"):
            added_picks = [r for r in different if r["predictions"][after] not in r["end_pool"]]
            pairs[f"{before}_to_{after}"]["added_step_selected"] = len(added_picks)
            pairs[f"{before}_to_{after}"]["added_step_selected_correct"] = sum(
                r["correct"][name][after] for r in added_picks)
    newly_covered = [r["trace_id"] for r in different if set(r[field]).isdisjoint(r["end_pool"])
                     and not set(r[field]).isdisjoint(r["all_pool"])]
    return dict(initial_top3_outside=len(outside), coverage=coverage, policies=metrics,
                paired=pairs, added_coverage_ids=newly_covered)


def costs(records):
    dbpath = OUT / "native/decisions.sqlite3"
    with sqlite3.connect(dbpath.resolve().as_uri() + "?mode=ro", uri=True) as db:
        calls = {k: json.loads(v) for k, v in db.execute("select key, response from decisions")}
    present = set()
    logical = {}
    for policy in POLICIES:
        keys = [r["keys"][policy] for r in records if r["keys"].get(policy)]
        if len(keys) != sum(r["moved"] for r in records):
            raise ValueError(f"Missing decisions for {policy}")
        for r in records:
            if r["moved"] and calls[r["keys"][policy]]["choice"] != r["predictions"][policy]:
                raise ValueError(f"{r['trace_id']}: choice differs from stored decision")
        present.update(keys)
        logical[policy] = dict(requests=len(keys), unique=len(set(keys)),
                               input_tokens=sum(calls[k]["tokens"] for k in keys))
    by_origin = {}
    for key in sorted(present):
        response = calls[key]
        entry = by_origin.setdefault(response["origin"], dict(requests=0, input_tokens=0))
        entry["requests"] += 1
        entry["input_tokens"] += response["tokens"]
    manifest = read_json(OUT / "native/manifest.json")
    return dict(logical=logical, unique=len(present), unused_database_keys=len(set(calls) - present),
                unique_input_tokens=sum(calls[k]["tokens"] for k in present),
                by_origin=by_origin, model_revision=manifest["model_revision"],
                checkpoint_tag=manifest["checkpoint"]["tag"])


def report(summary, records):
    n = len(records)
    strict = summary["strict"]
    different = summary["different_pools"]
    sp = strict["policies"]
    pool_delta = strict["paired"]["end_full_to_all_full"]["all"]
    view_delta = strict["paired"]["end_full_to_end_path"]["all"]
    lines = ["# 固定原依赖追查路径的四种 Kev 终判", "",
             f"同一批 {n:,} 条训练轨迹，沿用 Kev 检查点 `{summary['cost']['checkpoint_tag']}`、初始 Top3 和原版依赖追查实际走过的三条路径。"
             f"{summary['no_move']} 条三路均未移动，四组都保留初排第一名。其余 {n-summary['no_move']:,} 条参与终判。", "",
             "①③可读任务与全部公开步骤原文。②④可读同一任务与三条路径走过的完整步骤原文，并按原时间顺序合并去重。"
             "①②可选起点和终点，③④还可选途中的步骤。原依赖追查的终判只在终点中选择。", "",
             f"按严格标注，四组正确数分别是 {sp['end_full']['correct']}、{sp['end_path']['correct']}、"
             f"{sp['all_full']['correct']}、{sp['all_path']['correct']}，初排第一名为 {sp['initial']['correct']}。"
             f"读全轨迹时，把中间节点加入候选的净变化为 {pool_delta['net']:+d} 条。"
             f"固定起点和终点候选，改为只读路径后，{view_delta['wrong_to_correct']} 条由错变对，"
             f"{view_delta['correct_to_wrong']} 条由对变错，净变化为 {view_delta['net']:+d} 条。", ""]
    for name, title in (("strict", "严格训练标注"), ("benchmark", "数据集原始标注")):
        s = summary[name]
        lines += [f"## {title}", "", "错→对、对→错以初排第一名为参照。旧法两列以原依赖追查终判为参照。", "",
                  "| 终判 | 正确 / 总数 | 正确率 | 初排错→对 | 初排对→错 | 净增 | Top3 外追回 | 旧法错→对 | 旧法对→错 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for p, text in NAMES.items():
            m = s["policies"][p]
            a, o = m["vs_initial"], m["vs_original"]
            lines.append(f"| {text} | {m['correct']}/{n:,} | {m['accuracy']:.2%} | "
                         f"{a['wrong_to_correct']} | {a['correct_to_wrong']} | {a['net']:+d} | "
                         f"{m['outside_top3_rescued']}/{s['initial_top3_outside']} | "
                         f"{o['wrong_to_correct']} | {o['correct_to_wrong']} |")
        lines += ["", "| 候选范围 | 含至少一个标注 / 总数 | 初始 Top3 全错时可覆盖 |",
                  "|---|---:|---:|"]
        for key, title in (("top3", "初排 Top3"), ("end_pool", "起点＋终点"), ("all_pool", "所有路径节点")):
            c = s["coverage"][key]
            lines.append(f"| {title} | {c['covered']}/{n:,} | "
                         f"{len(c['outside_top3_covered_ids'])}/{s['initial_top3_outside']} |")
        lines += ["", f"{different} 条轨迹扩池后确实多出候选。下表所有箭头均为前一组→后一组。", "",
                  "| 逐条配对 | 终判输入不同 | 输出改变 | 错→对 | 对→错 | 净增 | 仅在候选不同的轨迹上，错→对 / 对→错 |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for before, after in PAIRS:
            delta = s["paired"][f"{before}_to_{after}"]
            both, subset = delta["all"], delta["different_pools"]
            lines.append(f"| {NAMES[before][0]}→{NAMES[after][0]} | {delta['distinct_ballots']} | {both['changed_step']} | "
                         f"{both['wrong_to_correct']} | {both['correct_to_wrong']} | {both['net']:+d} | "
                         f"{subset['wrong_to_correct']} / {subset['correct_to_wrong']} |")
        lines += [""]
    lines += ["## 扩池后新增可覆盖的严格标注", ""]
    for r in records:
        if r["trace_id"] in strict["added_coverage_ids"]:
            additions = sorted(set(r["all_pool"]) - set(r["end_pool"]))
            fmt = lambda ss: "、".join(str(int(step[1:])) for step in ss)
            paths = "，".join("→".join(str(int(x[1:])) for x in p) for p in r["paths"])
            choices = "、".join(f"{NAMES[p][0]} 第 {int(r['predictions'][p][1:])} 步" for p in POLICIES)
            lines += [f"轨迹 `{r['trace_id']}` 的三条路径为 {paths}。严格标注为第 {fmt(r['gold_steps'])} 步，"
                      f"起点和终点池包含第 {fmt(r['end_pool'])} 步，扩池多出第 {fmt(additions)} 步。四组终判为 {choices}。", ""]
    strict_pairs = strict["paired"]
    for a, b, scope in (("end_full", "all_full", "读完整轨迹"), ("end_path", "all_path", "只读路径")):
        change = strict_pairs[f"{a}_to_{b}"]
        lines += [f"{scope}时，扩池后 Kev 有 {change['added_step_selected']} 条选中了新加入的中间步骤，"
                  f"其中 {change['added_step_selected_correct']} 条命中严格标注。", ""]
    lines += ["下表列出固定原文后，扩池实际改变输出的全部轨迹。", "",
              "| 轨迹 | 新增可选步骤 | 严格标注 | 读全轨迹，①→③ | 只读路径，②→④ |",
              "|---|---|---|---|---|"]
    for row in records:
        pred = row["predictions"]
        if pred["end_full"] == pred["all_full"] and pred["end_path"] == pred["all_path"]:
            continue
        additions = "、".join(str(int(x[1:])) for x in sorted(set(row["all_pool"]) - set(row["end_pool"])))
        gold = "、".join(str(int(x[1:])) for x in row["gold_steps"])
        lines.append(f"| `{row['trace_id']}` | {additions} | {gold} | "
                     f"{int(pred['end_full'][1:])}→{int(pred['all_full'][1:])} | "
                     f"{int(pred['end_path'][1:])}→{int(pred['all_path'][1:])} |")
    lines += [""]
    examples = []
    for old_ok, new_ok in ((True, False), (False, True)):
        row = next((r for r in records if r["correct"]["strict"]["end_full"] == old_ok
                    and r["correct"]["strict"]["end_path"] == new_ok), None)
        if row:
            examples.append(row)
    if examples:
        lines += ["## 候选固定、改变可读原文的实例", "",
                  "| 轨迹 | 可选步骤 | 严格标注 | ① 读全轨迹 | ② 只读路径 |", "|---|---|---|---:|---:|"]
        for row in examples:
            steps = "、".join(str(int(x[1:])) for x in row["end_pool"])
            gold = "、".join(str(int(x[1:])) for x in row["gold_steps"])
            p = row["predictions"]
            lines.append(f"| `{row['trace_id']}` | {steps} | {gold} | {int(p['end_full'][1:])} | "
                         f"{int(p['end_path'][1:])} |")
        lines += [""]
    c = summary["cost"]
    lines += ["## 终判计算量", "", "| 终判组 | 逻辑终判请求 | 组内不同请求 | 逻辑输入 tokens |", "|---|---:|---:|---:|"]
    for p in POLICIES:
        a = c["logical"][p]
        lines.append(f"| {NAMES[p]} | {a['requests']:,} | {a['unique']:,} | {a['input_tokens']:,} |")
    lines += ["", f"四组合并去重后共 {c['unique']:,} 个不同请求，共 {c['unique_input_tokens']:,} 个输入 tokens。"
              "下表按决策库记录的来源拆分，逻辑重放和相同请求的跨组复用只在相应的逻辑成本中重复计数。", "",
              "| 决策来源 | 不同请求 | 输入 tokens |", "|---|---:|---:|"]
    origins = {"identical_full": "复用旧版全轨迹裁决", "identical_local": "复用旧版局部原文裁决", "native_single": "本次实际新增推理"}
    for origin, d in c["by_origin"].items():
        lines.append(f"| {origins[origin]} | {d['requests']:,} | {d['input_tokens']:,} |")
    lines += ["", "正确率衡量同一训练集上的逐例结果。候选覆盖为选对的上限。严格口径使用冻结训练目标中权重大于零的步骤，"
              "原始口径接受各数据集指定的任一标注步骤。", ""]
    REPORT.write_text("\n".join(lines), encoding="utf-8")


def main():
    records = join_inputs()
    summary = dict(total=len(records), no_move=sum(not row["moved"] for row in records),
                   different_pools=sum(row["pools_differ"] for row in records))
    summary.update({name: label_summary(records, name) for name in LABELS_BY_NAME})
    summary["cost"] = costs(records)
    write_jsonl(OUT / "evaluation/paired.jsonl", records)
    write_json(OUT / "evaluation/summary.json", summary)
    report(summary, records)


if __name__ == "__main__":
    main()
