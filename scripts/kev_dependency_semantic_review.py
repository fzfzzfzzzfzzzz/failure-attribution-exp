"""Cross-check the 38 case readings against the frozen search, strict labels, and verbatim public logs."""
from collections import Counter
import json
from pathlib import Path
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fa_exp.io import read_json, read_jsonl

PUB = ROOT / "results/kev_recursive_train_20261127"
FULL = ROOT / "results/kev_recursive_full_context_20261128"
REVIEW = FULL / "evaluation/semantic38_review"
REPORT = ROOT / "reports/KEV_DEPENDENCY_38_SEMANTIC_REVIEW_20261128.md"
CLASSES = {"A": "漏掉明显的标注责任步骤", "B": "Kev 选的另一步确有可核验的问题", "C": "仅凭日志难以区分责任"}


def case_numbers(named_ids):
    return "、".join(str(int(i[1:])) for i in named_ids)


def numbered_index(path):
    return {record["trace_id"]: (i, record) for i, record in enumerate(read_jsonl(path), 1)}


def local_winners(record, marks, db):
    winners = set()
    for branch in record["branches"]["dependency"]:
        for rd in branch["rounds"]:
            if marks.isdisjoint(rd["candidates"]):
                continue
            row = db.execute("select response from decisions where key=?", (rd["judgment"],)).fetchone()
            choice = json.loads(row[0])["choice"]
            if choice not in rd["candidates"] or choice in marks:
                raise ValueError(f"Unexpected local winner at {record['trace_id']}: {choice}")
            winners.add(choice)
    return sorted(winners)


def classify(gold_clear, alternative_error):
    if alternative_error:
        return "B"
    return "A" if gold_clear else "C"


def assess_local_choices(reviews, native, public):
    notes = {}
    for file in sorted(REVIEW.glob("local_*.json")):
        for row in read_json(file):
            key = (row["id"], row["step"])
            if key in notes or type(row["error"]) is not bool or not row["why"].strip():
                raise ValueError(f"Invalid local review at {key}")
            notes[key] = row
    used = set()
    with sqlite3.connect((FULL / "native/decisions.sqlite3").resolve().as_uri() + "?mode=ro", uri=True) as db:
        for r in reviews:
            tid = r["id"]
            r["local_winners"] = local_winners(native[tid], set(r["gold"]), db)
            if not r["local_winners"]:
                raise ValueError(f"No local winners at {tid}")
            r["local_notes"] = []
            any_error = False
            contents = {s["step_id"]: s["content"] for s in public[tid][1]["steps"]}
            for sid in r["local_winners"]:
                if sid == r["kev"]:
                    any_error |= r["class"] == "B"
                    continue
                note = notes[tid, sid]
                if not note["quote"].strip() or note["quote"] not in contents[sid]:
                    raise ValueError(f"Local review quote missing at {tid}/{sid}")
                used.add((tid, sid))
                r["local_notes"].append(note)
                any_error |= note["error"]
            r["local_class"] = classify(r["gold_clear"], any_error)
    if used != set(notes):
        raise ValueError(f"Reviews for extraneous local decisions: {set(notes) - used}")


def main():
    public_path = PUB / "public_inputs.jsonl"
    public = numbered_index(public_path)
    label = dict(read_jsonl_id(PUB / "evaluation/train_labels.jsonl"))
    native = dict(read_jsonl_id(FULL / "native/results.jsonl"))
    expected = set()
    for tid, rec in native.items():
        marks = set(label[tid]["gold_steps"])
        branches = rec["branches"]["dependency"]
        if (marks.isdisjoint(rec["top3"]) and any(not marks.isdisjoint(b["evaluated"]) for b in branches)
                and all(marks.isdisjoint(b["path"]) for b in branches)):
            expected.add(tid)
    reviews = [r for fname in ("gaia","math","science","simpleqa") for r in read_json(REVIEW / (fname + ".json"))]
    if len(reviews) != 38 or len(expected) != 38 or {r["id"] for r in reviews} != expected:
        raise ValueError("Review IDs do not exactly match all 38 never-selected dependency traces")
    for r in reviews:
        tid = r["id"]
        _, case = public[tid]
        if (set(r["gold"]) != set(label[tid]["gold_steps"]) or r["kev"] != native[tid]["predictions"]["dependency"]
                or r["class"] not in CLASSES or type(r["gold_clear"]) is not bool
                or (r["class"] == "A" and not r["gold_clear"])):
            raise ValueError(f"Label, prediction or classification mismatch at {tid}")
        contents = {s["step_id"]:s["content"] for s in case["steps"]}
        contents["task"] = case["task_query"]
        cited = set()
        for ev in r["evidence"]:
            if not ev["quote"].strip() or ev["quote"] not in contents[ev["step"]]:
                raise ValueError(f"Evidence text does not occur at {tid}/{ev['step']}: {ev['quote']!r}")
            cited.add(ev["step"])
        if r["kev"] not in cited or not cited.intersection(r["gold"]):
            raise ValueError(f"Missing evidence for either the predicted or a gold step at {tid}")

    assess_local_choices(reviews, native, public)
    counts = Counter(r["class"] for r in reviews)
    local_counts = Counter(r["local_class"] for r in reviews)
    both = sum(r["class"] == "B" and r["gold_clear"] for r in reviews)
    local_both = sum(r["local_class"] == "B" and r["gold_clear"] for r in reviews)
    direct = sum(r["kev"] in r["local_winners"] for r in reviews)
    lines = ["# Kev 漏选标注的 38 条训练轨迹原文复核", "",
             "全轨迹依赖追查中，有 42 条训练轨迹的初排前三都没命中，但后续某轮把标注列入了选项。其中 38 条的三条分支始终没有选中过标注。本报告逐条复核这 38 条，包括此前讨论的基站题 0208。可接受标注取冻结训练目标中权重大于零的全部步骤。", "",
             "## 汇总", "", "| 逐条复核结论 | 比较当轮胜过标注的步骤 | 比较整条追查最终选的步骤 |", "|---|---:|---:|"]
    for key, name in CLASSES.items():
        lines.append(f"| {name} | {local_counts[key]} | {counts[key]} |")
    lines.extend(["", f"每列各计 38 条。当轮一列只看实际给出标注选项的回合。有多个不同胜者时逐个检查，至少一个胜者有明确问题即计入第二类。{direct} 条的最终归责步骤曾在这些回合直接胜过标注，另外 {len(reviews) - direct} 条最终归责落在别处。", "",
                  f"标注步骤与另一步都能查到明确问题的轨迹，当轮口径有 {local_both} 条，最终口径有 {both} 条。它们在各列都只计入第二类。", "",
                  "## 复核口径", "",
                  "逐条对读任务、标注步骤、Kev 所选步骤及其上下游。错误依据包括偏离具体指令、推导自相矛盾、代码不满足任务要求，或声称已经查证却没有相应的取证记录。对工具只显示局部页面的情况，保留该工具有机会读到其他正文的可能。答案与参考不同、转述上游答案、搜索遇到拦截，本身都不足以认定该步新犯了错。", "",
                  "评的是步骤，包含这一步的工具返回。GAIA 0174 的局部胜者是第 2 步，错误证据来自搜索摘要自相矛盾。日志能定位这份错误信息何时进入轨迹，责任是否在执行检索的代理上仍需另判。", "",
                  "当 Kev 选中的步骤有上述可核验的问题时，优先计入第二类，同时记录标注步骤有无明确偏差。其余案例中，日志清楚显示至少一个标注步骤出现与任务相关的错误，且有更充分的理由归责于它的，计入第一类。证据不足以支持前两类的归入第三类。", "",
                  "这是知晓标注和预测后的模型辅助定性复核，未做独立人工盲审，也没有通过修正并重跑来验证唯一因果责任。Who&When Pro 用已知注入位置评分。计数描述这个预选的训练子集。[数据集说明](../data/raw/whowhen_pro/README.md) · [原来的 42 条分解](KEV_DEPENDENCY_42_CASES_20261128.md)", ""])
    for key,name in CLASSES.items():
        subset = sorted((r for r in reviews if r["local_class"] == key),key=lambda x:x["id"])
        lines.extend([f"## 按当轮判定 · {name}（{len(subset)} 条）",""])
        for r in subset:
            n,_ = public[r["id"]]
            lines.extend([f"### {r['id']}", "",
                          f"标注第 {case_numbers(r['gold'])} 步，当轮胜者为第 {case_numbers(r['local_winners'])} 步，最终选第 {case_numbers([r['kev']])} 步。"
                          f"{'标注步骤的偏差可从日志核对' if r['gold_clear'] else '标注步骤的责任证据有限'}。"
                          f"按最终选择归入「{CLASSES[r['class']]}」。", "",
                          r["rationale"], ""])
            quoted = {(ev["step"], ev["quote"]) for ev in r["evidence"]}
            for ev in r["evidence"]:
                title = "题面" if ev["step"] == "task" else "第 " + case_numbers([ev["step"]]) + " 步"
                q = " ".join(ev["quote"].split())
                lines.append(f"- {title}写道「{q}」")
            for note in r["local_notes"]:
                number = case_numbers([note["step"]])
                quote = " ".join(note["quote"].split())
                excerpt = "" if (note["step"], note["quote"]) in quoted else f"该步写道「{quote}」。"
                lines.append(f"- 当轮胜出的第 {number} 步。{note['why']}{excerpt}")
            source_link = public_path.relative_to(ROOT).as_posix()
            lines.extend(["",f"[完整轨迹第 {n} 行](../{source_link})，在 JSONL 中检索 `{r['id']}` 可定位原文。",""])
    REPORT.write_text("\n".join(lines),encoding="utf-8")
    print(json.dumps(dict(n=len(reviews), final=counts, local=local_counts, final_both=both, local_both=local_both, direct=direct)))


def read_jsonl_id(path):
    return ((r["trace_id"],r) for r in read_jsonl(path))


if __name__ == "__main__":
    main()
