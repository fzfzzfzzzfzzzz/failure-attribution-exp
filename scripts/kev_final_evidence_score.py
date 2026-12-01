"""Score fixed final policies on original train labels after all native pairs have been decided."""
from collections import Counter
import json
import sqlite3

from kev_final_confidence import ROOT, LABELS, evaluate, indexed, predictions, ranked_disagreements
from fa_exp.io import read_json, read_jsonl, write_json, write_jsonl

OUT = ROOT / "results/kev_final_evidence_20261128"
REPORT = ROOT / "reports/KEV_FINAL_EVIDENCE_20261128.md"
NAMES = {
    "initial": "直接取 Kev 初排第一名",
    "walk": "沿用原依赖追查终判",
    "confidence": "仅按初排置信度，低于 0.5 时改判",
    "matched": "仅按初排置信度，与证据裁决接受同样多的改判",
    "plain": "相同两步读全文，按原 Kev 归责指令二选一",
    "evidence": "逐项查找后续采用与纠正，再读全文二选一",
}


def main():
    rows = indexed(read_jsonl(OUT / "native/decisions.jsonl"))
    pairs = predictions()
    rank = ranked_disagreements(pairs)
    ids = [r["trace_id"] for r in rank]
    if len(ids) != 71 or set(rows) != set(ids):
        raise ValueError("Unfinished native predictions")
    accepted = {"initial": set(), "walk": set(ids),
                "confidence": {r["trace_id"] for r in rank if r["accept_p_lt_half"]}}
    for mode in ("plain", "evidence"):
        accepted[mode] = {tid for tid, r in rows.items() if r[mode + "_choice"] == r["challenger"]}
    accepted["matched"] = set(ids[:len(accepted["evidence"])])
    labels = indexed(read_jsonl(LABELS))
    marks = {tid: set(r["gold_steps"]) for tid, r in labels.items()}
    benchmark = {tid: set(r["benchmark_gold_steps"]) for tid, r in labels.items()}
    if pairs.keys() != labels.keys():
        raise ValueError("Label population changed")
    metrics = {name: evaluate(pairs, marks, accepted[name]) for name in NAMES}
    alternate = {name: evaluate(pairs, benchmark, accepted[name]) for name in NAMES}
    m = metrics["evidence"]
    if (metrics["confidence"] != read_json(OUT / "confidence/primary.json")["metrics"]
            or metrics["matched"] != read_json(OUT / "confidence/matched_curve.json")[str(m["accepted"])]):
        raise ValueError("Confidence policy replay mismatch")
    replay = read_json(OUT / "evaluation/independent_replay.json")
    for name in ("plain", "evidence"):
        for metric, column, result in (("strict", metrics, "gold_steps"), ("benchmark", alternate, "benchmark_gold_steps")):
            independent = replay["metrics"][metric][name]
            for ours, theirs in (("correct", "correct"), ("retained_gain", "fixes_kept"), ("blocked_harm", "harms_blocked"),
                                 ("accepted", "accepted_changes")):
                if column[name][ours] != independent[theirs]:
                    raise ValueError(f"Independent scoring mismatch at {name}/{result}/{ours}")

    wstats = Counter()
    outcome_rows = []
    for tid in sorted(rows):
        r = rows[tid]
        b, c = r["baseline"], r["challenger"]
        for w in r["witnesses"]:
            status = "no_later_step" if not w["tested"] else ("none" if w["choice"] == "none" else "pointed_to_step")
            wstats[w["kind"], status] += 1
        for sid in (b, c):
            pointers = [w["choice"] for w in r["witnesses"] if w["candidate"] == sid]
            if "none" not in pointers:
                wstats["both_named"] += 1
                wstats["same_named"] += len(set(pointers)) == 1
        group = ("both_correct" if b in marks[tid] and c in marks[tid] else "original_harm" if b in marks[tid]
                 else "original_fix" if c in marks[tid] else "both_wrong")
        outcome_rows.append(dict(trace_id=tid, group=group, baseline=b, challenger=c, gold_steps=sorted(marks[tid]),
                                 p_initial=pairs[tid]["p_initial"],
                                 chosen={name: c if tid in accepted[name] else b for name in NAMES},
                                 witnesses=r["witnesses"]))
    paired = {}
    for comp in ("confidence", "matched", "plain", "walk", "initial"):
        win = loss = 0
        for r in outcome_rows:
            g = set(r["gold_steps"])
            e = r["chosen"]["evidence"] in g
            other = r["chosen"][comp] in g
            win += e and not other
            loss += other and not e
        assert win - loss == m["correct"] - metrics[comp]["correct"]
        paired[comp] = dict(evidence_only_correct=win, comparator_only_correct=loss)
    calls = OUT / "native/calls.sqlite3"
    with sqlite3.connect(calls.resolve().as_uri() + "?mode=ro", uri=True) as db:
        origin = Counter(json.loads(row[0])["origin"] for row in db.execute("select response from calls"))
    write_jsonl(OUT / "evaluation/paired.jsonl", outcome_rows)
    witness_counts = {kind: {s: wstats[kind, s] for s in ("no_later_step", "none", "pointed_to_step")}
                      for kind in ("adoption", "correction")}
    write_json(OUT / "evaluation/summary.json", dict(strict=metrics, benchmark=alternate, paired_evidence_vs=paired,
                                                      witnesses=witness_counts, both_witnesses_named=wstats["both_named"],
                                                      same_witness_named_twice=wstats["same_named"], distinct_calls_by_origin=origin))
    lines = ["# 冻结依赖追查后的 Kev 终判实验", "",
             "使用与前次实验相同的 1,181 条训练轨迹和同一个 Kev 检查点。每条沿用已存的初排与依赖路径。仅在原初排首选和依赖追查结论不同的 71 条上重新裁决。其余 1,110 条沿用共同答案。", "",
             "## 结果", "",
             "| 终判规则 | 接受改判 / 71 | 原先 16 条误改中挡住 | 原先 17 条纠错中保住 | 最终正确 / 1,181 | 对比初排净增 |",
             "|---|---:|---:|---:|---:|---:|"]
    for name, label in NAMES.items():
        s = metrics[name]
        lines.append(f"| {label} | {s['accepted']} | {s['blocked_harm']} | {s['retained_gain']} | "
                     f"{s['correct']}（{s['correct']/s['total']:.2%}） | {s['net']:+d} |")
    lines.extend(["", "表中用冻结训练目标的可接受步骤评分。71 条分歧包括 17 条追查改对、16 条追查改错、19 条两步都符合标注和 19 条两步都不符合标注。每种方法在同一批轨迹上评分。", "",
                  "## 如何裁决", "",
                  "两个候选按原文时间顺序排列。Kev 对每一步分别查找后续采用了该错误的步骤、实际纠正了该错误的步骤。允许从全部后续步骤中指认一条，也可选择无证据。候选位于轨迹末尾时直接记为无后续。随后将四个判断交回 Kev，请它对照完整原文核实，判断纠正哪个候选更可能避免失败。末步可直接影响输出。Kev 的判别头返回步骤编号与概率，引用是否属实需要核对。两项概率显示为相同时均保留初排。", "",
                  "普通二选一使用相同全文、相同候选和候选顺序，保留原归责指令。固定阈值对照只读初排首选的原始全局概率。等改判数对照接受初排置信度最低的若干条，数量等于证据规则实际接受数，同分按轨迹 ID 的 SHA-256 排序。阈值与接受规则均不使用标签。", "",
                  "## 逐条对照", "",
                  "| 与证据裁决比较 | 只有证据裁决正确 | 只有对照正确 |", "|---|---:|---:|"])
    for name, counts in paired.items():
        lines.append(f"| {NAMES[name]} | {counts['evidence_only_correct']} | {counts['comparator_only_correct']} |")
    lines.extend(["", "## Kev 指出的后续步骤", "",
                  "| 问题 | 指向具体步骤 | Kev 选择无证据 | 候选已是末步 |", "|---|---:|---:|---:|"])
    for k, display in (("adoption", "后续采用"), ("correction", "后续纠正")):
        w = witness_counts[k]
        lines.append(f"| {display} | {w['pointed_to_step']} | {w['none']} | {w['no_later_step']} |")
    lines.extend(["", f"一共检查 142 个候选。有 {wstats['both_named']} 个候选在采用、纠正两问都指到了具体步骤，其中 "
                  f"{wstats['same_named']} 个候选的两次回答指向同一步。一个后续步骤可以先采用再纠正，检查这两项判断需要回到原文。", "",
                  "例如 GAIA 0012 的题目问要添加什么字符，第 4 步却说要删掉开头的 r，第 5 步再次要求删除它。Kev 对第 4 步给出的采用与纠正记录都指向第 5 步。原文能支持采用，看不到纠正。在这一例中，普通二选一和原依赖追查都选中标注的第 1 步，证据裁决回到了初排第 4 步。单条预测无法揭示最后改判的内部原因。",
                  "", "[原始轨迹](../results/kev_recursive_train_20261127/public_inputs.jsonl)，检索 `gaia_magentic-one_0012`（第 32 行）。"])
    lines.extend(["", f"共核验 {sum(origin.values())} 个不同的评分请求，其中 {origin['native']} 个进行了本次推理，"
                  f"{origin['identical_frozen_request']} 个复用了输入逐字一致的冻结决策。所有新推理均核对检查点指纹、模型修订号、bf16 精度与完整输入长度。", "",
                  f"按数据集原始可接受步骤另行评分，初排命中 {alternate['initial']['correct']} 条，原追查 {alternate['walk']['correct']} 条，"
                  f"0.5 置信度规则 {alternate['confidence']['correct']} 条，等改判数置信度规则 {alternate['matched']['correct']} 条，"
                  f"普通二选一 {alternate['plain']['correct']} 条，证据裁决 {alternate['evidence']['correct']} 条。", "",
                  "这些轨迹参与过 Kev 微调。复核采用现有执行日志，未通过修复步骤后重新执行任务来验证因果效果。", "",
                  "[71 条逐案结果](../results/kev_final_evidence_20261128/evaluation/paired.jsonl) · "
                  "[冻结提示与输入指纹](../results/kev_final_evidence_20261128/native/manifest.json) · "
                  "[独立逐项复核](../results/kev_final_evidence_20261128/evaluation/independent_replay.json)", ""])
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(dict(main=m, same_coverage=metrics["matched"], plain=metrics["plain"], paired=paired)))


if __name__ == "__main__":
    main()
