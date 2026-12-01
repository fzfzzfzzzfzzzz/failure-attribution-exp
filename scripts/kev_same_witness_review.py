"""Verify the qualitative readings against native pointers, score the lost fixes, and render the casebook."""
from collections import Counter, defaultdict
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results/kev_final_evidence_20261128"
DIR = RUN / "evaluation/same_witness44"
PUBLIC = ROOT / "results/kev_recursive_train_20261127/public_inputs.jsonl"
WALK = ROOT / "results/kev_recursive_full_context_20261128/native/results.jsonl"
LABELS = PUBLIC.parent / "evaluation/train_labels.jsonl"
REPORT = ROOT / "reports/KEV_SAME_WITNESS_44_20261128.md"
FILES = ["gaia", "simpleqa", "science", "math_misc"]
EXTRA = ["extra_gaia", "extra_simpleqa", "extra_science", "extra_math"]
CATEGORIES = {
    "both": "先采用、再纠正同一个错误",
    "repeat": "沿用错误，误标为纠正",
    "corrected_only": "纠正了原错，未见该步先采用它",
    "mixed": "沿用一处错误，同时纠正另一处",
    "other": "同一错误的沿用或纠正缺少证据",
}


def jsonl(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def annotations(files):
    index = {}
    for name in files:
        for row in json.loads((DIR / f"{name}.json").read_text(encoding="utf-8")):
            key = (row["id"], row["candidate"])
            if key in index:
                raise ValueError(f"Duplicate reading at {key}")
            index[key] = row
    return index


def validate_quotes(case, row):
    original = {s["step_id"]: s["content"] for s in case["steps"]}
    original["task"] = case["task_query"]
    cited = set()
    for quote in row["quotes"]:
        sid, fragment = quote["step"], quote["text"]
        if not fragment.strip() or fragment not in original[sid]:
            raise ValueError(f"Unmatched quote at {row['id']}/{sid}: {fragment!r}")
        cited.add(sid)
    required = {row["candidate"], row["witness"]} - {"none"}
    if not required <= cited:
        raise ValueError(f"Incomplete evidence at {row['id']}/{row['candidate']}")


def index_native():
    gold = {r["trace_id"]: set(r["gold_steps"]) for r in jsonl(LABELS)}
    walk = {r["trace_id"]: r for r in jsonl(WALK)}
    finals = list(jsonl(RUN / "native/decisions.jsonl"))
    paired = {r["trace_id"]: r for r in jsonl(RUN / "evaluation/paired.jsonl")}
    assert len(finals) == len(paired) == 71
    assert len(walk) == len(gold) == 1181
    assert {r["trace_id"] for r in finals} == set(paired)
    assert {tid for tid, r in walk.items() if r["predictions"]["dependency"] != r["baseline"]} == set(paired)
    same, missed, missed_pairs = {}, {}, {}
    for f in finals:
        tid = f["trace_id"]
        b, c = f["baseline"], f["challenger"]
        assert (b, c) == (walk[tid]["baseline"], walk[tid]["predictions"]["dependency"])
        assert f["witnesses"] == paired[tid]["witnesses"]
        assert f["evidence_choice"] == paired[tid]["chosen"]["evidence"]
        lost = b not in gold[tid] and c in gold[tid] and f["evidence_choice"] == b
        if lost:
            missed[tid] = dict(initial=b, search=c)
        for sid in (b, c):
            pointers = {w["kind"]: w["choice"] for w in f["witnesses"] if w["candidate"] == sid}
            a, correction = pointers["adoption"], pointers["correction"]
            if a == correction and a != "none":
                same[tid, sid] = a
            if lost:
                missed_pairs[tid, sid] = correction
    assert len(same) == 44 and len({tid for tid, _ in same}) == 38
    assert len(missed) == 8 and len(missed_pairs) == 16
    return same, missed, missed_pairs


def step(sid):
    return str(int(sid[1:]))


def quote_lines(row):
    for q in row["quotes"]:
        label = "题面" if q["step"] == "task" else "第 " + step(q["step"]) + " 步"
        excerpt = " ".join(q["text"].split())
        yield f"- {label}写道「{excerpt}」"


def main():
    same, missed, missed_pairs = index_native()
    rows, extra = annotations(FILES), annotations(EXTRA)
    assert rows.keys() == same.keys()
    assert extra.keys() == (missed_pairs.keys() - same.keys())
    raw = {case["trace_id"]: (num, case) for num, case in enumerate(jsonl(PUBLIC), 1)}
    counts = Counter()
    lost_evidence = defaultdict(list)
    for key, row in {**rows, **extra}.items():
        tid, sid = key
        w = row["witness"]
        validate_quotes(raw[tid][1], row)
        if key in same:
            assert w == same[key] and row["category"] in CATEGORIES
            counts[row["category"]] += 1
            is_repeat = row["category"] == "repeat"
        else:
            assert isinstance(row["repeat_as_correction"], bool)
            is_repeat = row["repeat_as_correction"]
        if key in missed_pairs:
            assert w == missed_pairs[key] and not (w == "none" and is_repeat)
            lost_evidence[tid].append(dict(candidate=sid, witness=w, shared=key in same, repeat=is_repeat))
    assert all(len(lost_evidence[tid]) == 2 for tid in missed)
    lost_shared = {tid for tid, pairs in lost_evidence.items() if any(r["shared"] for r in pairs)}
    lost_shared_repeat = {tid for tid, pairs in lost_evidence.items() if any(r["shared"] and r["repeat"] for r in pairs)}
    lost_any_repeat = {tid for tid, pairs in lost_evidence.items() if any(r["repeat"] for r in pairs)}
    repeat_traces = {tid for (tid, _), row in rows.items() if row["category"] == "repeat"}
    summary = dict(candidates=len(rows), trajectories=len({r["id"] for r in rows.values()}),
                   counts={cat: counts[cat] for cat in CATEGORIES}, repeat_trajectories=len(repeat_traces), lost_total=len(missed),
                   lost_with_shared_pointer=sorted(lost_shared),
                   lost_with_shared_repeat=sorted(lost_shared_repeat), lost_with_any_repeat=sorted(lost_any_repeat),
                   lost_correction_checks=dict(sorted(lost_evidence.items())))
    (DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["# Kev 把采用和纠正指到同一步的 44 个候选", "",
             "逐个核对原实验中两个指针都指向同一具体后续步骤的候选。计数单位是「轨迹、候选步骤、Kev 指出的后续步骤」这一组，覆盖 38 条不同轨迹。每组对照任务、候选原文、后续步骤与中间记录。整个复核沿用冻结预测。", "",
             "| 原文支持的判断 | 候选数 |", "|---|---:|"]
    lines += [f"| {name} | {counts[cat]} |" for cat, name in CATEGORIES.items()]
    lines += ["| 合计 | 44 |", "",
              "“先采用后纠正”要求在指向的那一步先用候选的某个错误结论、条件或产物作判断，随后又实际撤销或修复同一个错误。引用旧主张来反驳不算采用。对同一候选的两个不同错误分别沿用与修复时单列。“沿用错误”也包括继续使用错误口径或缺少依据的推断，没有证据证明结论数值错误时只指出其推断问题。缺证据类包括各指针找错步骤、只提出核查和复述了公开日志无法证伪的说法。", "",
              f"公开日志能核对 {counts['repeat']} 个候选的具体错误在后续仍被沿用，去重后涉及 {len(repeat_traces)} 条轨迹。SciBench Debate 0110 中两个候选都在已有验算反驳 3.0 的情况下写出 3.0，最终步骤又输出 3.0。按候选计两个，日志无法确定终答只来自其中哪一个。", "",
              "主统计只依据执行原文及其中可复算的量。单凭输出相同或与标注不符，仍不足以判定沿用了同一错误。这是对冻结决策的定性复核。", "",
              "## 原追查改对、证据裁决却没保住的 8 条", "",
              f"{len(lost_shared)} 条有双指同一步的候选，其中 {len(lost_shared_repeat)} 条有经原文确认的“沿用错误却标为纠正”。进一步核对所有 8 条的 16 个候选及其纠正指针后，按轨迹去重共 {len(lost_any_repeat)} 条出现这种误判。", "",
              "| 轨迹 | 初排 → 追查 → 证据裁决 | 各候选的纠正指针 | 有无把重复错误判成纠正 |", "|---|---|---|---|"]
    for tid, info in sorted(missed.items()):
        pointer_text = []
        for r in sorted(lost_evidence[tid], key=lambda x: x["candidate"]):
            pos = step(r["witness"]) if r["witness"] != "none" else "无"
            pointer_text.append(f"{step(r['candidate'])}→{pos}" + ("（复错）" if r["repeat"] else ""))
        b, c = step(info["initial"]), step(info["search"])
        lines.append(f"| `{tid}` | {b} → {c} → {b} | {'，'.join(pointer_text)} | {'有' if tid in lost_any_repeat else '未见'} |")
    lines += ["", "这张表记录同一轨迹里是否出现该误判。要确定它是否导致最终丢掉纠错，需要替换或移除该项见证后再比较终判。", "",
              "## 44 个候选的逐项原文证据", "",
              "标题中的两个数依次是候选步和 Kev 两次共同指向的后续步。[完整公开日志](../results/kev_recursive_train_20261127/public_inputs.jsonl)可用轨迹 ID 或下面的行号定位。", ""]
    for cat, name in CATEGORIES.items():
        if counts[cat]:
            lines += [f"### {name}（{counts[cat]} 个）", ""]
        for (tid, sid), row in sorted(rows.items()):
            if row["category"] != cat:
                continue
            lines += [f"#### {tid} · {step(sid)} → {step(row['witness'])}（原文第 {raw[tid][0]} 行）",
                      "", row["rationale"], "", *quote_lines(row), ""]
    lines += ["## 8 条丢失纠错轨迹中其余候选的纠正指针", ""]
    for (tid, sid), row in sorted(extra.items()):
        pos = step(row["witness"]) if row["witness"] != "none" else "无"
        lines += [f"### {tid} · {step(sid)} → {pos}", "", row["rationale"], "", *quote_lines(row), ""]
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "lost_correction_checks"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
